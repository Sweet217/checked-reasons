"""cr_eval.stats on known values."""
from __future__ import annotations

import math

import pytest

from checked_reasons import config
from cr_eval import stats


def close(a, b, tol=1e-4):
    return abs(a - b) <= tol


# --------------------------------------------------------------------------- Wilson

def test_wilson_known_values():
    low, high = stats.wilson(5, 10)
    assert close(low, 0.236593) and close(high, 0.763407)
    low, high = stats.wilson(0, 10)
    assert low == 0.0 and close(high, 0.277533)
    low, high = stats.wilson(10, 10)
    assert close(low, 0.722467) and high == 1.0
    assert stats.wilson(0, 0) == (0.0, 1.0)


def test_wilson_named_cause_interval_of_the_plan():
    # 12 of 16 named causes gives about (0.51, 0.90)
    low, high = stats.wilson(12, 16)
    assert round(low, 2) == 0.51 and round(high, 2) == 0.90


def test_wilson_refuses_bad_counts():
    with pytest.raises(ValueError):
        stats.wilson(3, 2)
    with pytest.raises(ValueError):
        stats.wilson(-1, 2)


# --------------------------------------------------------------------------- exact tests

def test_sign_test_known_values():
    assert stats.sign_test(9, 1) == pytest.approx(22 / 1024)
    assert stats.sign_test(1, 9) == pytest.approx(22 / 1024)
    assert stats.sign_test(10, 0) == pytest.approx(2 / 1024)
    assert stats.sign_test(5, 5) == 1.0
    assert stats.sign_test(0, 0) == 1.0
    # 40 discordant items with 26 helped: two-sided binomial p
    expect = 2 * sum(math.comb(40, i) for i in range(15)) / 2 ** 40
    assert stats.sign_test(26, 14) == pytest.approx(expect)


def test_mcnemar_exact_known_values():
    assert stats.mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert stats.mcnemar_exact(1, 9) == pytest.approx(22 / 1024)
    assert stats.mcnemar_exact(3, 3) == 1.0
    with pytest.raises(ValueError):
        stats.mcnemar_exact(-1, 2)


# --------------------------------------------------------------------------- Holm

def test_holm_known_values():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5, 0.01]) == pytest.approx([0.5, 0.02])
    assert stats.holm([0.02, 0.02]) == pytest.approx([0.04, 0.04])
    assert stats.holm([0.6, 0.7]) == pytest.approx([1.0, 1.0])
    assert stats.holm([]) == []


def test_holm_is_monotone_in_the_order_of_the_raw_p_values():
    raw = [0.001, 0.2, 0.011, 0.04, 0.013]
    adj = stats.holm(raw)
    order = sorted(range(len(raw)), key=lambda i: raw[i])
    assert all(adj[order[k]] <= adj[order[k + 1]] for k in range(len(raw) - 1))
    assert all(a >= r for a, r in zip(adj, raw))


def test_holm_refuses_non_p_values():
    with pytest.raises(ValueError):
        stats.holm([1.5])


# --------------------------------------------------------------------------- percentiles and bootstraps

def test_percentile_interpolates():
    assert stats.percentile([1, 2, 3, 4], 0.5) == 2.5
    assert stats.percentile([1, 2, 3, 4], 0.0) == 1
    assert stats.percentile([1, 2, 3, 4], 1.0) == 4
    assert stats.percentile([7], 0.3) == 7
    with pytest.raises(ValueError):
        stats.percentile([], 0.5)


def test_bootstrap_constant_values_collapse():
    assert stats.bootstrap_mean([0.25] * 30, resamples=200) == (0.25, 0.25, 0.25)


def test_bootstrap_is_seeded_and_brackets_the_mean():
    vals = [0.0, 1.0] * 50
    a = stats.bootstrap_mean(vals, resamples=2000, seed=0)
    b = stats.bootstrap_mean(vals, resamples=2000, seed=0)
    c = stats.bootstrap_mean(vals, resamples=2000, seed=1)
    assert a == b
    assert a != c
    mean, low, high = a
    assert mean == 0.5
    assert 0.35 < low < 0.5 < high < 0.65
    # the standard error of a mean of 100 coin flips is 0.05, so the 95% interval is about +-0.098
    assert close(high - low, 0.196, tol=0.03)


def test_bootstrap_uses_the_configured_resamples(monkeypatch):
    monkeypatch.setattr(config, "BOOTSTRAP_RESAMPLES", 50)
    calls = []
    real = stats.random.Random.choices

    def counting(self, *a, **k):
        calls.append(1)
        return real(self, *a, **k)

    monkeypatch.setattr(stats.random.Random, "choices", counting)
    stats.bootstrap_mean([1.0, 2.0, 3.0])
    assert len(calls) == 50


def test_bootstrap_refuses_empty_input():
    with pytest.raises(ValueError):
        stats.bootstrap_mean([])


def test_cluster_bootstrap_resamples_whole_clusters():
    mean, low, high = stats.cluster_bootstrap_mean([1, 1, 0, 0], ["a", "a", "b", "b"], resamples=500)
    assert mean == 0.5
    assert low == 0.0 and high == 1.0          # a draw of two clusters gives 0, 0.5 or 1
    one = stats.cluster_bootstrap_mean([0.2, 0.4, 0.9], ["x", "x", "x"], resamples=100)
    assert one == pytest.approx((0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        stats.cluster_bootstrap_mean([1.0], ["a", "b"])


def test_stratified_bootstrap_weights_groups_equally():
    point, low, high = stats.stratified_bootstrap_mean({"a": [1.0, 1.0, 1.0, 1.0], "b": [0.0]}, resamples=100)
    assert (point, low, high) == (0.5, 0.5, 0.5)
    with pytest.raises(ValueError):
        stats.stratified_bootstrap_mean({"a": []})


def test_bootstrap_statistic_counts_undefined_resamples():
    units = [(1, 0), (0, 0), (1, 1)]

    def ratio(us):
        den = sum(u[1] for u in us)
        return None if den == 0 else sum(u[0] for u in us) / den

    point, low, high, undefined = stats.bootstrap_statistic(units, ratio, resamples=300, seed=0)
    assert point == 2.0
    assert undefined > 0
    assert low is not None and low <= high


# --------------------------------------------------------------------------- paired differences and claims

def test_paired_counts_helped_hurt_unchanged():
    base = {"a": 0.0, "b": 1.0, "c": 0.5, "d": 1.0}
    other = {"a": 1.0, "b": 0.0, "c": 0.5, "e": 1.0}
    p = stats.paired(base, other)
    assert (p["n"], p["helped"], p["hurt"], p["unchanged"]) == (3, 1, 1, 1)
    assert p["only_base"] == 1 and p["only_other"] == 1
    s = stats.paired_summary(base, other, resamples=100)
    assert s["mean_diff"] == 0.0 and s["sign_p"] == 1.0


def test_pool_folds_means_each_items_differences():
    pooled = stats.pool_folds({"fold1": {"a": 1.0, "b": 0.0}, "fold2": {"a": 0.0, "c": 0.5}})
    assert pooled == {"a": 0.5, "b": 0.0, "c": 0.5}


def test_claim_rules():
    assert stats.claim_helps(0.01, [0.02, 0.03])
    assert not stats.claim_helps(0.01, [0.02, -0.01])
    assert not stats.claim_helps(-0.01, [0.02, 0.03])
    assert not stats.claim_helps(None, [0.1])
    assert stats.claim_no_harm([{"helped": 10, "hurt": 5, "n": 400}, {"helped": 3, "hurt": 3, "n": 250}])
    assert not stats.claim_no_harm([{"helped": 4, "hurt": 5, "n": 400}])
    assert not stats.claim_no_harm([{"helped": 40, "hurt": 21, "n": 400}])     # 21 > 5% of 400
    assert stats.claim_no_harm([{"helped": 40, "hurt": 20, "n": 400}])         # exactly 5% is allowed
    assert stats.claim_no_harm([{"helped": 3, "hurt": 3, "n": 60}])            # 3 of 60, compared exactly
    assert not stats.claim_no_harm([{"helped": 9, "hurt": 1, "n": 400}, {"helped": 0, "hurt": 1, "n": 60}])
    assert not stats.claim_no_harm([])
    assert stats.claim_beats(0.001) and not stats.claim_beats(0.0) and not stats.claim_beats(None)
