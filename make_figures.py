"""Draw the article's figures and formula images into figures/.

Run it from this folder, after investigate_hlr.py, with:
    .venv/bin/python make_figures.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_and_chart import BLUE, GRID, ORANGE, SURFACE, TEXT, TEXT_SECONDARY, style

DATA_FILE = "data/settles.acl16.learning_traces.13m.csv.gz"
OUT = "figures"
PAPER_MAE = 0.128


def formulas():
    images = {
        "formula_recall.png": r"$p = 2^{-\Delta / h}$",
        "formula_halflife.png": r"$\hat{h} = 2^{\Theta \cdot x}$",
        "formula_loss.png": r"$\ell = (p - \hat{p})^2 + \alpha\,(h - \hat{h})^2 + \lambda\,\Vert\Theta\Vert^2$",
    }
    for name, text in images.items():
        fig = plt.figure(figsize=(6, 1), facecolor="white")
        fig.text(0.5, 0.5, text, fontsize=28, ha="center", va="center", color=TEXT)
        fig.savefig(f"{OUT}/{name}", dpi=200, bbox_inches="tight", pad_inches=0.15, facecolor="white")
        plt.close(fig)


def forgetting_curve():
    days = np.linspace(0, 14, 300)
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for h, label, color in ((1, "Just learned: half-life 1 day", ORANGE),
                            (7, "Practiced a lot: half-life 7 days", BLUE)):
        ax.plot(days, 2 ** (-days / h), color=color, linewidth=2.5, label=label)
        ax.plot([h], [0.5], "o", color=color, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
    ax.axhline(0.5, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    ax.text(14, 0.53, "50%: one half-life has passed", ha="right", color=TEXT_SECONDARY, fontsize=11)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Days since last practice", color=TEXT_SECONDARY, fontsize=11)
    ax.set_ylabel("Chance you remember the word", color=TEXT_SECONDARY, fontsize=11)
    ax.set_title("How memory fades in the model: p = 2^(-days / half-life)", loc="left", color=TEXT, fontsize=13)
    ax.legend(frameon=False, loc="upper right", fontsize=11, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_forgetting_curve.png", dpi=200)
    plt.close(fig)


def shuffle_runs():
    runs = pd.read_csv("hlr_seed_runs.csv")
    runs = runs[runs.variant == "hlr"].copy()
    # Seed 2016 first (the run that failed), then the others in order.
    runs["order"] = np.where(runs.seed == 2016, -1, runs.seed)
    runs = runs.sort_values("order").reset_index(drop=True)
    failed = runs.mae > 2 * PAPER_MAE
    runs[["seed", "mae", "auc", "cor_h"]].assign(failed=np.where(failed, "yes", "no")).to_csv(
        "shuffle_runs.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    x = np.arange(len(runs))
    ax.scatter(x[~failed], runs.mae[~failed], s=70, color=BLUE, zorder=3, label="Matched the paper")
    ax.scatter(x[failed], runs.mae[failed], s=70, color=ORANGE, zorder=3, label="Failed")
    for i in x[failed]:
        ax.annotate(f"MAE {runs.mae[i]:.3f}", (i, runs.mae[i]), xytext=(10, -4), textcoords="offset points",
                    color=TEXT, fontsize=11)
    ax.axhline(PAPER_MAE, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    ax.text(-0.5, PAPER_MAE - 0.025, f"paper's MAE ({PAPER_MAE})", ha="left",
            color=TEXT_SECONDARY, fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(runs.seed.astype(str), color=TEXT, fontsize=11)
    ax.set_xlim(-0.6, len(runs) - 0.4)
    ax.set_ylim(0, max(0.45, runs.mae.max() * 1.12))
    ax.set_xlabel("Random seed (shuffle order)", color=TEXT_SECONDARY, fontsize=11)
    ax.set_ylabel("MAE on the test set (lower is better)", color=TEXT_SECONDARY, fontsize=11)
    ax.set_title(f"Same code, same data, {len(runs)} shuffle orders: {failed.sum()} failed",
                 loc="left", color=TEXT, fontsize=13)
    ax.legend(frameon=False, loc="center right", fontsize=11, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_shuffle_runs.png", dpi=200)
    plt.close(fig)


def recall_distribution():
    p = pd.read_csv(DATA_FILE, usecols=["p_recall"]).p_recall
    buckets = {
        "0%": (p == 0).mean(),
        "1-49%": ((p > 0) & (p < 0.5)).mean(),
        "50%": (p == 0.5).mean(),
        "51-99%": ((p > 0.5) & (p < 1)).mean(),
        "100%": (p == 1).mean(),
    }
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    labels, shares = list(buckets), np.array(list(buckets.values())) * 100
    colors = [BLUE if label == "100%" else TEXT_SECONDARY for label in labels]
    ax.bar(labels, shares, color=colors, width=0.6)
    for i, share in enumerate(shares):
        ax.text(i, share + 1.2, f"{share:.1f}%", ha="center", color=TEXT, fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of the word's exercises answered right in that session", color=TEXT_SECONDARY, fontsize=11)
    ax.set_ylabel("Share of all 12.9M rows", color=TEXT_SECONDARY, fontsize=11)
    ax.set_title("Most practice sessions are perfect scores", loc="left", color=TEXT, fontsize=13)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_recall_distribution.png", dpi=200)
    plt.close(fig)
    print({k: round(v, 4) for k, v in buckets.items()})


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    formulas()
    forgetting_curve()
    shuffle_runs()
    recall_distribution()
    print(f"saved figures to {OUT}/ and shuffle_runs.csv")
