"""Remake the evaluation plots in docs/ from docs/worth_applying_scores.csv.

The CSV holds one anonymised row per job: which split it is in (tune = the 13
jobs the prompts were written against, heldout = 14 jobs no prompt saw), the
truth (1 = worth applying), each prompt version's yes/no, and v5's must-have
coverage score. No job names or texts are included.

    pip install matplotlib numpy
    python scripts/make_plots.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "worth_applying_scores.csv"
OUT = ROOT / "docs" / "eval_plots.png"

VERSIONS = ["v2", "v3", "v4", "v5"]
SPLITS = [("tune", "First 13 jobs (prompts tuned on these)"), ("heldout", "14 held-out jobs")]
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
N_BOOT = 2000


def load():
    with DATA.open() as f:
        rows = list(csv.DictReader(f))
    split = np.array([r["split"] for r in rows])
    truth = np.array([int(r["label"]) for r in rows])
    preds = {v: np.array([int(r[f"{v}_apply"]) for r in rows]) for v in VERSIONS}
    coverage = np.array([float(r["v5_coverage"]) for r in rows])
    return split, truth, preds, coverage


def acc_ci(correct, rng):
    correct = np.asarray(correct, dtype=float)
    idx = rng.integers(0, len(correct), size=(N_BOOT, len(correct)))
    boots = correct[idx].mean(axis=1)
    return correct.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def roc(score, truth):
    cuts = np.unique(np.concatenate([[np.inf], score, [-np.inf]]))[::-1]
    pos, neg = truth.sum(), (1 - truth).sum()
    tpr = np.array([((score >= c) & (truth == 1)).sum() / pos for c in cuts])
    fpr = np.array([((score >= c) & (truth == 0)).sum() / neg for c in cuts])
    # AUC = chance a random true-yes job scores above a random true-no job (ties count half)
    p, n = score[truth == 1], score[truth == 0]
    auc = ((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n))
    return fpr, tpr, auc


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    split, truth, preds, coverage = load()
    rng = np.random.default_rng(0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    fig.patch.set_facecolor("white")

    # Panel 1: accuracy vs truth, tuned-on jobs vs held-out jobs
    x = np.arange(len(VERSIONS))
    width = 0.36
    for k, ((name, label), color) in enumerate(zip(SPLITS, [BLUE, ORANGE])):
        m = split == name
        stats = [acc_ci(preds[v][m] == truth[m], rng) for v in VERSIONS]
        mean = np.array([s[0] for s in stats])
        lo = mean - np.array([s[1] for s in stats])
        hi = np.array([s[2] for s in stats]) - mean
        xs = x + (k - 0.5) * width
        ax1.bar(xs, mean, width - 0.04, color=color, label=label, zorder=2)
        ax1.errorbar(xs, mean, yerr=[lo, hi], fmt="none", ecolor=TEXT, elinewidth=1.2, capsize=3, zorder=3)
        for xi, mi in zip(xs, mean):
            ax1.text(xi, 0.02, f"{mi:.0%}", ha="center", va="bottom", color="white", fontsize=9, fontweight="bold", zorder=4)
    base = max(truth.mean(), 1 - truth.mean())
    ax1.axhline(base, color=TEXT2, linestyle="--", linewidth=1.2, zorder=1, label=f"always give the most common answer ({base:.0%})")
    ax1.set_xticks(x, ["v2\nrubric", "v3\nlearnable gaps", "v4\nindustry = blocking", "v5\n>= 80% must-haves"])
    ax1.set_ylim(0, 1.18)
    ax1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax1.set_ylabel("accuracy vs truth", color=TEXT)
    ax1.set_title("Worth applying? Accuracy per prompt version (95% bootstrap intervals)", color=TEXT, fontsize=11, loc="left")
    ax1.legend(frameon=False, loc="upper left", fontsize=9, ncol=2)
    style(ax1)

    # Panel 2: ROC of v5's must-have coverage score vs truth
    fpr, tpr, auc = roc(coverage, truth)
    ax2.plot([0, 1], [0, 1], color=TEXT2, linestyle="--", linewidth=1.2)
    ax2.text(0.62, 0.55, "chance", color=TEXT2, fontsize=9, rotation=38)
    ax2.plot(fpr, tpr, color=BLUE, linewidth=2)  # ties between yes and no jobs draw as diagonals
    at = coverage >= 0.8
    cut_tpr = (at & (truth == 1)).sum() / truth.sum()
    cut_fpr = (at & (truth == 0)).sum() / (1 - truth).sum()
    ax2.plot(cut_fpr, cut_tpr, "o", markersize=9, color=ORANGE, markeredgecolor="white", markeredgewidth=2, zorder=3)
    ax2.annotate("80% must-have cut", (cut_fpr, cut_tpr), xytext=(cut_fpr + 0.08, cut_tpr - 0.16), color=TEXT, fontsize=9,
                 arrowprops={"arrowstyle": "-", "color": TEXT2})
    ax2.text(0.97, 0.05, f"AUC = {auc:.2f}\n{len(truth)} jobs", ha="right", va="bottom", color=TEXT, fontsize=10)
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_xlabel("false positive rate (truth = no, agent = yes)", color=TEXT)
    ax2.set_ylabel("true positive rate (truth = yes, agent = yes)", color=TEXT)
    ax2.set_title("v5 must-have coverage as a score (ROC)", color=TEXT, fontsize=11, loc="left")
    style(ax2)
    ax2.grid(axis="x", color=GRID, linewidth=0.8)

    fig.tight_layout()
    fig.savefig(OUT, dpi=200)
    print(f"wrote {OUT.relative_to(ROOT)} (AUC {auc:.2f})")


if __name__ == "__main__":
    main()
