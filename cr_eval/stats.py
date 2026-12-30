"""Statistics for the evaluation, standard library only.

Every interval here is seeded (config.SEED by default), so a re-run of the scoring gives the same numbers.

* `wilson`: the Wilson score interval of a proportion (flag precision, named-cause rates).
* `sign_test` and `mcnemar_exact`: exact two-sided binomial tests at p = 0.5 on discordant counts (helped against
  hurt items; CR against REFLECT on paired planted trials).
* `bootstrap_mean`: the percentile interval of a mean over item resamples (the per-fold paired difference).
* `cluster_bootstrap_mean`: the same, resampling whole clusters (squad2 articles, e2e records) as a sensitivity
  check.
* `stratified_bootstrap_mean`: the equal-weight mean of several groups' means (across tasks), resampling items
  within each group.
* `holm`: Holm's step-down adjustment of a family of p values, returned in input order.
* `pool_folds`, `paired`: per-item differences and their pooling over folds.
* `claim_helps`, `claim_no_harm`, `claim_beats`: the claim rules fixed before any gold was opened.

Percentiles use linear interpolation between order statistics (position q x (n - 1) in the sorted list).
"""
from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any, Callable, Iterable, Mapping, Sequence

from checked_reasons import config

Z95 = 1.959963984540054          # the two-sided 95% normal quantile


# --------------------------------------------------------------------------- proportions

def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes of n. (0.0, 1.0) when n is 0."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if n == 0:
        return 0.0, 1.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    low, high = max(0.0, center - half), min(1.0, center + half)
    if k == 0:
        low = 0.0
    if k == n:
        high = 1.0
    return low, high


def _binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided p value of k (or fewer, by symmetry of p = 0.5) successes in n trials."""
    if n == 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def sign_test(helped: int, hurt: int) -> float:
    """Exact two-sided sign test p value (ties already left out). 1.0 when there is no discordant item."""
    if helped < 0 or hurt < 0:
        raise ValueError("counts must not be negative")
    return _binom_two_sided(helped, helped + hurt)


def mcnemar_exact(b: int, c: int) -> float:
    """Exact McNemar p value on the discordant pairs (b: first right and second wrong; c: the reverse)."""
    if b < 0 or c < 0:
        raise ValueError("counts must not be negative")
    return _binom_two_sided(b, b + c)


# --------------------------------------------------------------------------- percentiles and bootstraps

def percentile(sorted_values: Sequence[float], q: float) -> float:
    """The q quantile (0 <= q <= 1) of an already sorted, non-empty sequence, by linear interpolation."""
    if not sorted_values:
        raise ValueError("percentile of an empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac


def _interval(stats: list[float], level: float) -> tuple[float, float]:
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    stats.sort()
    tail = (1.0 - level) / 2.0
    return percentile(stats, tail), percentile(stats, 1.0 - tail)


def _resamples(resamples: int | None) -> int:
    n = config.BOOTSTRAP_RESAMPLES if resamples is None else int(resamples)
    if n < 1:
        raise ValueError("resamples must be at least 1")
    return n


def _seed(seed: int | None) -> int:
    return config.SEED if seed is None else int(seed)


def bootstrap_mean(values: Sequence[float], *, resamples: int | None = None, seed: int | None = None,
                   level: float = 0.95) -> tuple[float, float, float]:
    """(mean, low, high): the percentile interval of the mean over item resamples (config.BOOTSTRAP_RESAMPLES
    resamples, seeded). An empty sequence raises ValueError."""
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("bootstrap of an empty sequence")
    n = len(vals)
    mean = sum(vals) / n
    rng = random.Random(_seed(seed))
    stats = [sum(rng.choices(vals, k=n)) / n for _ in range(_resamples(resamples))]
    low, high = _interval(stats, level)
    return mean, low, high


def cluster_bootstrap_mean(values: Sequence[float], clusters: Sequence[str], *, resamples: int | None = None,
                           seed: int | None = None, level: float = 0.95) -> tuple[float, float, float]:
    """(mean, low, high) with whole clusters resampled: each resample draws as many clusters as there are, with
    replacement, and takes the mean over every item of the drawn clusters. The point estimate is the plain item
    mean."""
    vals = [float(v) for v in values]
    if len(vals) != len(clusters):
        raise ValueError("values and clusters differ in length")
    if not vals:
        raise ValueError("bootstrap of an empty sequence")
    groups: dict[str, list[float]] = {}
    for v, c in zip(vals, clusters):
        groups.setdefault(str(c), []).append(v)
    names = sorted(groups)
    sums = [sum(groups[g]) for g in names]
    sizes = [len(groups[g]) for g in names]
    k = len(names)
    rng = random.Random(_seed(seed))
    stats = []
    for _ in range(_resamples(resamples)):
        picks = [rng.randrange(k) for _ in range(k)]
        stats.append(sum(sums[i] for i in picks) / sum(sizes[i] for i in picks))
    low, high = _interval(stats, level)
    return sum(vals) / len(vals), low, high


def stratified_bootstrap_mean(groups: Mapping[str, Sequence[float]], *, resamples: int | None = None,
                              seed: int | None = None, level: float = 0.95) -> tuple[float, float, float]:
    """(mean, low, high) of the equal-weight mean of the groups' means (across tasks), resampling items within
    each group. Groups are visited in sorted order so the draw does not depend on the mapping's order."""
    names = sorted(groups)
    data = [[float(v) for v in groups[g]] for g in names]
    if not data or any(not d for d in data):
        raise ValueError("every group needs at least one value")
    point = sum(sum(d) / len(d) for d in data) / len(data)
    rng = random.Random(_seed(seed))
    stats = []
    for _ in range(_resamples(resamples)):
        stats.append(sum(sum(rng.choices(d, k=len(d))) / len(d) for d in data) / len(data))
    low, high = _interval(stats, level)
    return point, low, high


def bootstrap_statistic(units: Sequence[Any], statistic: Callable[[Sequence[Any]], float | None], *,
                        resamples: int | None = None, seed: int | None = None,
                        level: float = 0.95) -> tuple[float | None, float | None, float | None, int]:
    """(point, low, high, undefined): a percentile interval for any statistic of resampled units (a ratio such as
    a lift or a restoration). Resamples where the statistic is undefined (None) are left out and counted."""
    units = list(units)
    if not units:
        return None, None, None, 0
    point = statistic(units)
    rng = random.Random(_seed(seed))
    stats: list[float] = []
    undefined = 0
    for _ in range(_resamples(resamples)):
        s = statistic(rng.choices(units, k=len(units)))
        if s is None or (isinstance(s, float) and not math.isfinite(s)):
            undefined += 1
        else:
            stats.append(float(s))
    if not stats:
        return point, None, None, undefined
    low, high = _interval(stats, level)
    return point, low, high, undefined


# --------------------------------------------------------------------------- multiple comparisons

def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm adjusted p values, in input order: the i-th smallest p (from 0) times (m - i), made monotone and
    capped at 1."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: (pvalues[i], i))
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        p = float(pvalues[i])
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"not a p value: {p}")
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[i] = running
    return adjusted


# --------------------------------------------------------------------------- paired differences

def paired(base: Mapping[str, float], other: Mapping[str, float], *, tol: float = 1e-12) -> dict[str, Any]:
    """Item-by-item comparison of two conditions on the same items: differences (other - base) on the shared
    ids, helped, hurt and unchanged counts. Ids present in only one mapping are counted, not compared."""
    shared = sorted(set(base) & set(other))
    diffs = {i: float(other[i]) - float(base[i]) for i in shared}
    helped = sum(1 for d in diffs.values() if d > tol)
    hurt = sum(1 for d in diffs.values() if d < -tol)
    return {"n": len(shared), "diffs": diffs, "helped": helped, "hurt": hurt,
            "unchanged": len(shared) - helped - hurt,
            "only_base": len(set(base) - set(other)), "only_other": len(set(other) - set(base))}


def paired_summary(base: Mapping[str, float], other: Mapping[str, float], *, resamples: int | None = None,
                   seed: int | None = None) -> dict[str, Any]:
    """The per-fold report: mean paired difference with its item-bootstrap interval, helped, hurt and the
    exact sign test."""
    p = paired(base, other)
    out = {k: v for k, v in p.items() if k != "diffs"}
    if p["n"]:
        mean, low, high = bootstrap_mean(list(p["diffs"].values()), resamples=resamples, seed=seed)
        out.update({"mean_diff": mean, "low": low, "high": high})
    else:
        out.update({"mean_diff": None, "low": None, "high": None})
    out["sign_p"] = sign_test(p["helped"], p["hurt"])
    return out


def pool_folds(diffs_by_fold: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """Per item, the mean of its differences over the folds that scored it (the pooled unit of 5.5)."""
    acc: dict[str, list[float]] = {}
    for fold in sorted(diffs_by_fold):
        for item, d in diffs_by_fold[fold].items():
            acc.setdefault(item, []).append(float(d))
    return {i: sum(v) / len(v) for i, v in sorted(acc.items())}


# --------------------------------------------------------------------------- claim rules (fixed in advance)

def claim_helps(pooled_low: float | None, fold_means: Iterable[float | None]) -> bool:
    """"Helps": the pooled lower bound is above 0 and every fold's mean difference points the same way (above 0)."""
    means = list(fold_means)
    return (pooled_low is not None and pooled_low > 0 and bool(means)
            and all(m is not None and m > 0 for m in means))


def claim_no_harm(cases: Iterable[Mapping[str, int]], *, max_share: float | None = None) -> bool:
    """"Does no harm": for every (task, fold) case, hurt items are no more than helped items and at most
    config.HARM_MAX_SHARE of the held-out items (compared exactly). Each case needs "helped", "hurt" and "n"."""
    share = Fraction(str(config.HARM_MAX_SHARE if max_share is None else max_share))
    cases = list(cases)
    if not cases:
        return False
    for c in cases:
        n = int(c["n"])
        if n <= 0 or c["hurt"] > c["helped"] or Fraction(int(c["hurt"])) > share * n:
            return False
    return True


def claim_beats(pooled_low: float | None) -> bool:
    """"Beats REFLECT": the pooled lower bound of CR - REFLECT is above 0."""
    return pooled_low is not None and pooled_low > 0


__all__ = [
    "Z95", "wilson", "sign_test", "mcnemar_exact", "percentile", "bootstrap_mean", "cluster_bootstrap_mean",
    "stratified_bootstrap_mean", "bootstrap_statistic", "holm", "paired", "paired_summary", "pool_folds",
    "claim_helps", "claim_no_harm", "claim_beats",
]
