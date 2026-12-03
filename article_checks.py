"""Check the numbers the article quotes, straight from the data and the saved weights.

Covers: row counts and the share of perfect scores, the two "lazy guess" baselines,
the "boys" example row, whether our Python scoring matches an independent
implementation, Pearson vs real Spearman for the half-life correlation, and what
the failed seed 2016 run actually predicts.

It needs the dataset, results/hlr.seed1.weights (from investigate_hlr.py) and the
prediction files from run_all.sh. Run it from this folder with:
    .venv/bin/python article_checks.py
It prints everything and also saves it to article_checks.txt. It also writes
results/hlr.seed1.preds (seed 1's test-set predictions, same format as run_all.sh).
"""

import math
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

import experiment_py3 as exp
from evaluate import BASE, METHODS, proc_auc, raw_auc

DATA_FILE = "data/settles.acl16.learning_traces.13m.csv.gz"
SEED1_WEIGHTS = "results/hlr.seed1.weights"
SEED2016_WEIGHTS = f"results/hlr.{BASE}.weights"  # run_all.sh's HLR run used seed 2016
SEED2016_PREDS = f"results/hlr.{BASE}.preds"
OUT = "article_checks.txt"

lines = []


def say(text=""):
    print(text, flush=True)
    lines.append(text)


def load_data():
    columns = ["p_recall", "delta", "learning_language", "ui_language", "lexeme_string",
               "history_seen", "history_correct", "session_seen", "session_correct"]
    dtypes = {"learning_language": "category", "ui_language": "category", "lexeme_string": "category"}
    df = pd.read_csv(DATA_FILE, usecols=columns, dtype=dtypes)
    # The same transformations as experiment_py3.read_data.
    df["p"] = df.p_recall.clip(0.0001, 0.9999)
    df["t"] = df.delta / (60 * 60 * 24)
    df["h"] = (-df.t / np.log2(df.p)).clip(exp.MIN_HALF_LIFE, exp.MAX_HALF_LIFE)
    df["right"] = df.history_correct
    df["wrong"] = df.history_seen - df.history_correct
    df["lex_key"] = df.learning_language.astype(str) + ":" + df.lexeme_string.astype(str)
    return df


def load_weights(path):
    weights = pd.read_csv(path, sep="\t", header=None, names=["k", "w"], keep_default_na=False,
                          quoting=3).set_index("k").w
    return weights.to_dict()


def predict(df, weights):
    """HLR's predict() from experiment_py3, vectorized. Unknown features have weight 0."""
    dp = (weights.get("right", 0.0) * np.sqrt(1 + df.right)
          + weights.get("wrong", 0.0) * np.sqrt(1 + df.wrong)
          + weights.get("bias", 0.0)
          + df.lex_key.map(weights).fillna(0.0).astype(float))
    with np.errstate(over="ignore"):
        hh = np.clip(np.power(2.0, dp), exp.MIN_HALF_LIFE, exp.MAX_HALF_LIFE)
    pp = np.clip(np.power(2.0, -df.t / hh), 0.0001, 0.9999)
    return pp.values, hh.values


def section(title):
    say()
    say(f"== {title} ==")


if __name__ == "__main__":
    df = load_data()
    split = int(0.9 * len(df))
    train, test = df.iloc[:split], df.iloc[split:]

    section("Rows and perfect scores")
    say(f"rows: {len(df):,} (train {len(train):,}, test {len(test):,})")
    for name, part in (("whole file", df), ("train", train), ("test", test)):
        say(f"{name}: mean p_recall {part.p_recall.mean():.4f}, "
            f"p_recall == 1: {(part.p_recall == 1).mean():.2%}, "
            f"p_recall == 0: {(part.p_recall == 0).mean():.2%}")

    section("Lazy-guess baselines on the test set (AUC is 0.5 for any constant)")
    train_mean = train.p.mean()
    for label, guess in (("always 'remembered' (0.9999, the code's clip)", 0.9999),
                         (f"training mean ({train_mean:.4f})", train_mean),
                         ("footnote 7's 0.859", 0.859)):
        say(f"{label}: MAE {(test.p - guess).abs().mean():.4f}")
    say("paper's Table 2 'Constant p-bar' row: MAE 0.175")

    section("Rebuilding predictions from saved weights")
    # Check the vectorized predict() against a file the real code wrote. The saved
    # weights are rounded to 4 decimals, so expect tiny differences.
    w2016 = load_weights(SEED2016_WEIGHTS)
    pp_2016, hh_2016 = predict(test, w2016)
    real = pd.read_csv(SEED2016_PREDS, sep="\t")
    say(f"seed 2016 vs run_all.sh's own file: max |pp diff| {np.abs(real.pp.values - pp_2016).max():.4f}, "
        f"MAE {np.abs(test.p.values - pp_2016).mean():.4f} (file: {np.abs(real.p - real.pp).mean():.4f})")
    w1 = load_weights(SEED1_WEIGHTS)
    pp_1, hh_1 = predict(test, w1)
    seed1 = pd.DataFrame({"p": test.p.values, "pp": pp_1, "h": test.h.values, "hh": hh_1})
    seed1.to_csv("results/hlr.seed1.preds", sep="\t", index=False, float_format="%.4f")
    say(f"seed 1 (rebuilt): MAE {np.abs(seed1.p - seed1.pp).mean():.4f}, "
        f"mean predicted p {seed1.pp.mean():.3f} -> results/hlr.seed1.preds")

    section("The 'boys' example (row 142)")
    boys = df[(df.lexeme_string.astype(str).str.startswith("boys/"))
              & (df.ui_language == "it") & (df.learning_language == "en")
              & (df.history_correct == 38) & (df.history_seen == 45)]
    for idx, row in boys.iterrows():
        one = df.loc[[idx]]
        pp, hh = predict(one, w1)
        say(f"row {idx} ({'train' if idx < split else 'test'}): {row.lexeme_string}, seen {row.history_seen}, "
            f"right {row.history_correct}, this session {row.session_correct}/{row.session_seen} "
            f"(p_recall {row.p_recall}), {row.t:.4f} days since last seen")
        say(f"  observed half-life (from the data): {row.h:.4f} days")
        say(f"  seed 1 model's predicted half-life: {hh[0]:.2f} days, predicted p: {pp[0]:.3f}")
    if boys.empty:
        say("no row matched")

    section("Scoring check: our functions vs SciPy's Mann-Whitney U (an independent AUC)")
    worst = 0.0
    for label, name, *_ in METHODS:
        preds = pd.read_csv(f"results/{name}.{BASE}.preds", sep="\t")
        labels = np.round(preds.p.values).astype(int)
        ours = raw_auc(labels, preds.pp.values)
        u = mannwhitneyu(preds.pp.values[labels == 1], preds.pp.values[labels == 0]).statistic
        theirs = u / (labels.sum() * (len(labels) - labels.sum()))
        mae_ours = exp.mae(list(preds.p), list(preds.pp))  # Duolingo's own mae()
        mae_np = np.abs(preds.p - preds.pp).mean()
        worst = max(worst, abs(ours - theirs), abs(mae_ours - mae_np))
        say(f"{label}: AUC ours {ours:.6f} / SciPy {theirs:.6f}; "
            f"MAE Duolingo's mae() {mae_ours:.6f} / NumPy {mae_np:.6f}")
    say(f"largest difference: {worst:.2e}")
    say("note: the paper's AUC for LR is 1 - raw AUC (R's pROC picks the direction); "
        f"proc_auc gives LR {proc_auc(np.round(pd.read_csv(f'results/lr.{BASE}.preds', sep=chr(9)).p.values).astype(int), pd.read_csv(f'results/lr.{BASE}.preds', sep=chr(9)).pp.values):.4f}")

    section("Half-life correlation: the code's 'spearmanr' is really Pearson (seed 1)")
    h_list, hh_list = list(seed1.h), list(seed1.hh)
    say(f"experiment.py's spearmanr(): {exp.spearmanr(h_list, hh_list):.4f}")
    say(f"SciPy pearsonr:              {pearsonr(seed1.h, seed1.hh)[0]:.4f}")
    say(f"SciPy spearmanr (real):      {spearmanr(seed1.h, seed1.hh)[0]:.4f}")
    say("paper's COR_h for HLR: 0.201")

    section("What the failed seed 2016 run predicts, vs seed 1 (test set)")
    for name, weights, hh, pp in (("seed 2016", w2016, hh_2016, pp_2016), ("seed 1", w1, hh_1, pp_1)):
        at_min = np.isclose(hh, exp.MIN_HALF_LIFE).mean()
        at_max = np.isclose(hh, exp.MAX_HALF_LIFE).mean()
        core = ", ".join(f"{k} {weights.get(k, 0):.3f}" for k in ("right", "wrong", "bias"))
        say(f"{name}: {core}")
        say(f"  predicted half-life: median {np.median(hh):.2f} days, "
            f"{at_min:.2%} stuck at 15 minutes, {at_max:.2%} stuck at 274 days; mean predicted p {pp.mean():.3f}")
        lex = sorted(((k, v) for k, v in weights.items() if ":" in k), key=lambda kv: abs(kv[1]), reverse=True)[:3]
        say("  largest word weights: " + ", ".join(f"{k} {v:.3f}" for k, v in lex))
    say(f"observed half-life on the test set: median {test.h.median():.2f} days, "
        f"{np.isclose(test.h, exp.MAX_HALF_LIFE).mean():.2%} at the 274-day cap")

    with open(OUT, "w") as f:
        f.write("\n".join(lines).lstrip() + "\n")
    print(f"\nsaved to {OUT}")
    sys.stdout.flush()
