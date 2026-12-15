"""Scores with uncertainties. Plain Python, no numpy, so it is easy to read.

Uncertainties come from the bootstrap: resample the test cases with
replacement many times, recompute the score each time, and take the spread.
With ~50 cases the statistical error on an accuracy is roughly +/- 10-15
percentage points, so small differences between prompts are usually noise.
The paired bootstrap below is the right tool to compare two configurations
on the same cases.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Callable, Sequence

from ..schema import FIT_LABELS

FAILED = "<no verdict>"


def accuracy(y: Sequence[str], yhat: Sequence[str]) -> float:
    if not y:
        return float("nan")
    return sum(a == b for a, b in zip(y, yhat)) / len(y)


def within_one(y: Sequence[str], yhat: Sequence[str], order: Sequence[str] = FIT_LABELS) -> float:
    """Ordinal accuracy: a prediction one level away counts as right. Failed runs count as wrong."""
    idx = {lab: i for i, lab in enumerate(order)}
    if not y:
        return float("nan")
    ok = 0
    for a, b in zip(y, yhat):
        if b in idx and abs(idx[a] - idx[b]) <= 1:
            ok += 1
    return ok / len(y)


def confusion(y: Sequence[str], yhat: Sequence[str], labels: Sequence[str]) -> dict[str, dict[str, int]]:
    cols = list(labels) + ([FAILED] if FAILED in yhat else [])
    m = {t: {p: 0 for p in cols} for t in labels}
    for a, b in zip(y, yhat):
        key = b if b in cols else FAILED
        m[a].setdefault(key, 0)
        m[a][key] += 1
    return m


def quadratic_kappa(y: Sequence[str], yhat: Sequence[str], order: Sequence[str] = FIT_LABELS) -> float:
    """Quadratic-weighted Cohen's kappa on an ordinal scale (1 = perfect, 0 = chance level).

    Pairs where the agent gave no verdict are dropped here; their rate is reported separately.
    """
    idx = {lab: i for i, lab in enumerate(order)}
    pairs = [(idx[a], idx[b]) for a, b in zip(y, yhat) if a in idx and b in idx]
    k, n = len(order), len(pairs)
    if n == 0:
        return float("nan")
    obs = [[0.0] * k for _ in range(k)]
    for i, j in pairs:
        obs[i][j] += 1
    row = [sum(r) for r in obs]
    col = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * obs[i][j]
            den += w * row[i] * col[j] / n
    return 1.0 - num / den if den else float("nan")


def closed_detection(y: Sequence[str], yhat: Sequence[str]) -> dict[str, float]:
    """Treat 'closed' as the positive class.

    missed_closed : closed jobs the agent called open/unclear (time wasted on dead jobs)
    false_closed  : open jobs the agent called closed (good jobs thrown away)
    """
    tp = sum(a == "closed" and b == "closed" for a, b in zip(y, yhat))
    fn = sum(a == "closed" and b != "closed" for a, b in zip(y, yhat))
    fp = sum(a != "closed" and b == "closed" for a, b in zip(y, yhat))
    n_closed = tp + fn
    n_open = len(y) - n_closed
    return {
        "recall_closed": tp / n_closed if n_closed else float("nan"),
        "precision_closed": tp / (tp + fp) if (tp + fp) else float("nan"),
        "missed_closed": fn,
        "false_closed": fp,
        "n_closed": n_closed,
        "n_open": n_open,
    }


def bootstrap_ci(
    y: Sequence[str],
    yhat: Sequence[str],
    metric: Callable[[Sequence[str], Sequence[str]], float],
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (point estimate, low, high) from a percentile bootstrap over cases."""
    point = metric(y, yhat)
    n = len(y)
    if n == 0:
        return point, float("nan"), float("nan")
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        ids = [rng.randrange(n) for _ in range(n)]
        v = metric([y[i] for i in ids], [yhat[i] for i in ids])
        if v == v:  # skip NaN
            vals.append(v)
    vals.sort()
    if not vals:
        return point, float("nan"), float("nan")
    lo = vals[int((1 - level) / 2 * len(vals))]
    hi = vals[min(len(vals) - 1, int((1 + level) / 2 * len(vals)))]
    return point, lo, hi


def paired_bootstrap_diff(
    correct_a: Sequence[bool], correct_b: Sequence[bool], n_boot: int = 5000, seed: int = 0
) -> dict[str, float]:
    """Compare two configurations scored on the same cases.

    Returns the accuracy difference B - A, its 95% interval, and the fraction of
    resamples in which B is not better than A (a one-sided bootstrap p-value).
    """
    assert len(correct_a) == len(correct_b)
    n = len(correct_a)
    d = [int(b) - int(a) for a, b in zip(correct_a, correct_b)]
    point = sum(d) / n if n else float("nan")
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        diffs.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
    diffs.sort()
    return {
        "diff": point,
        "low": diffs[int(0.025 * n_boot)],
        "high": diffs[int(0.975 * n_boot)],
        "p_not_better": sum(x <= 0 for x in diffs) / n_boot,
        "n_discordant": sum(x != 0 for x in d),
    }


def agreement_rate(runs_per_case: Sequence[Sequence[str]]) -> float:
    """Run-to-run consistency: share of cases where every repeat gave the same answer."""
    multi = [r for r in runs_per_case if len(r) > 1]
    if not multi:
        return float("nan")
    return sum(len(set(r)) == 1 for r in multi) / len(multi)


def majority(labels: Sequence[str]) -> str:
    """Most common label across repeats; ties go to the first seen."""
    c = Counter(labels)
    best = max(c.values())
    for lab in labels:
        if c[lab] == best:
            return lab
    return FAILED
