"""Score the prediction files in results/ the way evaluation.r does, in Python.

Run it from this folder, after run_all.sh, with:
    .venv/bin/python evaluate.py
"""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

BASE = "settles.acl16.learning_traces.13m"

# Label, file name, and the paper's Table 2 numbers (MAE, AUC, half-life correlation).
METHODS = [
    ("HLR", "hlr", 0.128, 0.538, 0.201),
    ("HLR -lex", "hlr.l", 0.128, 0.537, 0.160),
    ("HLR -h", "hlr.t", 0.350, 0.528, -0.143),
    ("HLR -lex -h", "hlr.l.t", 0.350, 0.528, -0.142),
    ("Leitner", "leitner", 0.235, 0.542, -0.098),
    ("Pimsleur", "pimsleur", 0.445, 0.510, -0.132),
    ("LR", "lr", 0.211, 0.513, None),
    ("LR -lex", "lr.l", 0.212, 0.514, None),
]


def raw_auc(labels, scores):
    """Chance a random recalled row outranks a random not-recalled row (ties count half)."""
    ranks = rankdata(scores)
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    return (ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def proc_auc(labels, scores):
    """What R's pROC reports: it flips direction if the not-recalled group scores higher."""
    auc = raw_auc(labels, scores)
    if np.median(scores[labels == 0]) > np.median(scores[labels == 1]):
        return 1 - auc
    return auc


if __name__ == "__main__":
    rows = []
    for label, name, paper_mae, paper_auc, paper_cor in METHODS:
        df = pd.read_csv(f"results/{name}.{BASE}.preds", sep="\t")
        # np.round sends 0.5 to 0, just like round() in R, so p = 0.5 counts as "not recalled".
        labels = np.round(df["p"].values).astype(int)
        rows.append(
            {
                "method": label,
                "test_rows": len(df),
                "mae": np.abs(df["p"] - df["pp"]).mean(),
                "paper_mae": paper_mae,
                "auc": proc_auc(labels, df["pp"].values),
                "raw_auc": raw_auc(labels, df["pp"].values),
                "paper_auc": paper_auc,
                # LR's half-life column is random numbers, so a correlation means nothing.
                "cor_h": None if name.startswith("lr") else spearmanr(df["h"], df["hh"]).correlation,
                "paper_cor_h": paper_cor,
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv("results_table.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
