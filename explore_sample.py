"""Load the first 100,000 rows of the Duolingo data and look at them.

Nothing is trained here. Run it from this folder with:
    .venv/bin/python explore_sample.py
"""

import math

import pandas as pd

DATA_FILE = "data/settles.acl16.learning_traces.13m.csv.gz"
N_ROWS = 100_000

# Limits copied from experiment.py in Duolingo's code.
MIN_HALF_LIFE = 15.0 / (24 * 60)  # 15 minutes, in days
MAX_HALF_LIFE = 274.0  # about 9 months, in days
MIN_P = 0.0001
MAX_P = 0.9999

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 60)


def clip(value, low, high):
    return min(max(value, low), high)


def observed_half_life(p, delta_days):
    """Formula 1 rearranged: h = -delta / log2(p), with Duolingo's limits."""
    return clip(-delta_days / math.log2(clip(p, MIN_P, MAX_P)), MIN_HALF_LIFE, MAX_HALF_LIFE)


# nrows stops reading early, so the 361 MB file never gets fully unpacked.
df = pd.read_csv(DATA_FILE, nrows=N_ROWS)

print("=== Shape (rows, columns) ===")
print(df.shape)

print("\n=== First 5 rows ===")
print(df.head())

print("\n=== Column types and missing values ===")
print(pd.DataFrame({"type": df.dtypes, "missing": df.isna().sum(), "unique": df.nunique()}))

print("\n=== Number summaries ===")
print(df.describe().T)

print("\n=== Do the columns match the README? ===")
same_p = (df["p_recall"] - df["session_correct"] / df["session_seen"]).abs() < 1e-3
print("p_recall == session_correct / session_seen:", f"{same_p.mean():.2%}")
print("history_correct <= history_seen:", f"{(df['history_correct'] <= df['history_seen']).mean():.2%}")
print("session_correct <= session_seen:", f"{(df['session_correct'] <= df['session_seen']).mean():.2%}")

print("\n=== Is the first 100,000 a fair sample? ===")
times = pd.to_datetime(df["timestamp"], unit="s")
print("earliest:", times.min(), "| latest:", times.max())
print("rows already in time order:", df["timestamp"].is_monotonic_increasing)
print("different students:", df["user_id"].nunique())
print("\nlanguage being learned:")
print(df["learning_language"].value_counts(normalize=True).round(3))
print("\ninterface language:")
print(df["ui_language"].value_counts(normalize=True).round(3))

print("\n=== Surprises to look at ===")
print("mean p_recall:", round(df["p_recall"].mean(), 3))
print("share of rows with p_recall exactly 1.0:", f"{(df['p_recall'] == 1).mean():.2%}")
print("share of rows with p_recall exactly 0.0:", f"{(df['p_recall'] == 0).mean():.2%}")
print("\ndelta in days, percentiles:")
print((df["delta"] / 86400).describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.99]).round(3))

half_lives = [observed_half_life(p, d / 86400) for p, d in zip(df["p_recall"], df["delta"])]
half_lives = pd.Series(half_lives)
print("\nobserved half-life in days, after Duolingo's limits:")
print(half_lives.describe(percentiles=[0.1, 0.5, 0.9]).round(3))
print("share stuck at the 274-day maximum:", f"{(half_lives == MAX_HALF_LIFE).mean():.2%}")
print("share stuck at the 15-minute minimum:", f"{(half_lives == MIN_HALF_LIFE).mean():.2%}")

print("\n=== A real row for the formula example ===")
# First row with a mix of right and wrong answers, a gap of 1 to 30 days, and some history.
# Staying under 30 days keeps the half-life well below the 274-day limit.
example = df[
    (df["p_recall"] > 0)
    & (df["p_recall"] < 1)
    & (df["delta"] >= 86400)
    & (df["delta"] <= 30 * 86400)
    & (df["history_seen"] >= 5)
].iloc[0]
print("row number:", example.name)
print(example)

p = example["p_recall"]
delta_days = example["delta"] / 86400
right = example["history_correct"]
wrong = example["history_seen"] - example["history_correct"]
h_observed = observed_half_life(p, delta_days)

print("\n--- Formula 1, working backwards from what happened ---")
print(f"p = {p:.4f}, delta = {delta_days:.4f} days")
print(f"h = -delta / log2(p) = {h_observed:.4f} days")
print(f"check: 2^(-delta/h) = {2 ** (-delta_days / h_observed):.4f}")

print("\n--- Formula 2, features for this row ---")
x_right = math.sqrt(1 + right)
x_wrong = math.sqrt(1 + wrong)
print(f"right = {right}, wrong = {wrong}")
print(f"x_right = sqrt(1 + right) = {x_right:.4f}")
print(f"x_wrong = sqrt(1 + wrong) = {x_wrong:.4f}")
print("x_bias = 1, x_this_word = 1")


def show_prediction(label, weights):
    dot = (
        weights["right"] * x_right
        + weights["wrong"] * x_wrong
        + weights["bias"]
        + weights["word"]
    )
    h = clip(2**dot, MIN_HALF_LIFE, MAX_HALF_LIFE)
    predicted = clip(2 ** (-delta_days / h), MIN_P, MAX_P)
    print(f"{label}: theta*x = {dot:.4f}, h = 2^{dot:.4f} = {h:.4f} days, predicted p = {predicted:.4f}")


show_prediction("All weights 0 (the untrained start)", dict(right=0, wrong=0, bias=0, word=0))
# Invented numbers, to show the arithmetic. They are NOT learned from data.
show_prediction("Invented weights", dict(right=0.5, wrong=-0.5, bias=1.0, word=0.2))
print(f"actual p for this row: {p:.4f}")

print("\n=== The problem with p = 1.0 ===")
perfect = df[(df["p_recall"] == 1) & (df["delta"] >= 86400)].iloc[0]
perfect_days = perfect["delta"] / 86400
print(f"row {perfect.name}: p = 1.0, delta = {perfect_days:.4f} days")
print("log2(1.0) = 0, so the formula would divide by zero. With p limited to 0.9999:")
print(f"h before the 274-day limit = {-perfect_days / math.log2(MAX_P):,.0f} days")
print(f"h after the limit = {observed_half_life(1.0, perfect_days):.4f} days")
