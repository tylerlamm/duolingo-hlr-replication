"""Compare our results with the paper's Table 2 and draw the two write-up charts.

Run it from this folder, after evaluate.py and investigate_hlr.py, with:
    .venv/bin/python compare_and_chart.py
"""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_FILE = "data/settles.acl16.learning_traces.13m.csv.gz"
WEIGHTS_FILE = "results/hlr.seed1.weights"

# Colors from the chart guidance's reference palette.
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"
ORANGE = "#eb6834"

# A typical history: the sample's median is 6 views, and most answers are right.
RIGHT, WRONG = 5, 1
EASY_KEY = "de:isst/essen<vblex><pri><p2><sg>"
HARD_KEY = "en:eats/eat<vblex><pri><p3><sg>"


def build_comparison():
    table = pd.read_csv("results_table.csv")
    runs = pd.read_csv("hlr_seed_runs.csv")
    # The two HLR rows use the median across the fixed seed list, including seed 2016.
    for label, variant in (("HLR", "hlr"), ("HLR -lex", "hlr-lex")):
        medians = runs[runs["variant"] == variant][["mae", "auc", "cor_h"]].median()
        row = table["method"] == label
        table.loc[row, ["mae", "auc", "cor_h"]] = medians.values

    p = pd.read_csv(DATA_FILE, usecols=["p_recall"])["p_recall"]
    split = int(0.9 * len(p))
    constant = p.iloc[:split].mean()
    constant_mae = (p.iloc[split:].clip(0.0001, 0.9999) - constant).abs().mean()
    table.loc[len(table)] = {"method": "Constant (mean recall)", "mae": constant_mae, "paper_mae": 0.175}

    for metric, paper in (("mae", "paper_mae"), ("auc", "paper_auc"), ("cor_h", "paper_cor_h")):
        table[f"{metric}_diff"] = table[metric] - table[paper]
    columns = ["method", "mae", "paper_mae", "mae_diff", "auc", "paper_auc", "auc_diff",
               "cor_h", "paper_cor_h", "cor_h_diff"]
    table[columns].to_csv("comparison_table.csv", index=False, float_format="%.3f")
    print(table[columns].round(3).to_string(index=False))
    return table


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, length=0, labelsize=11)


def half_life(weights, key):
    dot = (weights["right"] * math.sqrt(1 + RIGHT) + weights["wrong"] * math.sqrt(1 + WRONG)
           + weights["bias"] + weights[key])
    return 2**dot


def forgetting_chart():
    weights = {}
    with open(WEIGHTS_FILE) as f:
        for line in f:
            key, value = line.rstrip("\n").split("\t")
            weights[key] = float(value)

    days = np.linspace(0, 365, 400)
    curves = [
        ('Easier: German "isst" ("you eat")', half_life(weights, EASY_KEY), BLUE, (8, 8), "left"),
        ('Harder: English "eats"', half_life(weights, HARD_KEY), ORANGE, (-8, -20), "right"),
    ]

    fig, ax = plt.subplots(figsize=(8, 5), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for label, h, color, offset, align in curves:
        print(f"{label}: half-life {h:.1f} days")
        ax.plot(days, 2 ** (-days / h), color=color, linewidth=2, label=label)
        ax.plot([h], [0.5], "o", color=color, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(f"half-life: {h:.0f} days", (h, 0.5), xytext=offset, textcoords="offset points",
                    ha=align, color=TEXT, fontsize=11)
    ax.set_xlim(0, 365)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Days since last practice", color=TEXT_SECONDARY, fontsize=11)
    ax.set_ylabel("Predicted chance of remembering", color=TEXT_SECONDARY, fontsize=11)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(f"Forgetting curves for an easier and a harder word\n"
                 f"HLR model (seed 1), student with {RIGHT} right and {WRONG} wrong so far",
                 loc="left", color=TEXT, fontsize=13)
    ax.legend(frameon=False, loc="upper right", fontsize=11, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig("chart_forgetting_curves.png", dpi=200)


def error_chart(table):
    order = ["HLR", "HLR -lex", "Constant (mean recall)", "LR", "LR -lex", "Leitner",
             "HLR -h", "HLR -lex -h", "Pimsleur"]
    rows = table.set_index("method").loc[order]

    fig, ax = plt.subplots(figsize=(8, 5), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    positions = np.arange(len(rows))[::-1]
    ax.barh(positions, rows["mae"], height=0.55, color=BLUE)
    for y, value in zip(positions, rows["mae"]):
        ax.text(value + 0.006, y, f"{value:.3f}", va="center", color=TEXT, fontsize=11)
    ax.set_yticks(positions)
    ax.set_yticklabels(rows.index, color=TEXT, fontsize=11)
    ax.set_xlim(0, 0.5)
    ax.set_xlabel("Mean absolute error on the test set (lower is better)", color=TEXT_SECONDARY, fontsize=11)
    ax.set_title("Prediction error by method\nHLR rows are the median of six random seeds",
                 loc="left", color=TEXT, fontsize=13)
    fig.tight_layout()
    fig.savefig("chart_method_error.png", dpi=200)


if __name__ == "__main__":
    comparison = build_comparison()
    forgetting_chart()
    error_chart(comparison)
