"""Read two columns of the full dataset to see how it compares to the sample.

Nothing is trained here. Run it from this folder with:
    .venv/bin/python check_full_file.py
"""

import pandas as pd

DATA_FILE = "data/settles.acl16.learning_traces.13m.csv.gz"

rows = 0
p_total = 0.0
p_one = 0
p_zero = 0
blocks = []

# Reading in chunks means only a small part of the file is in memory at a time.
for chunk in pd.read_csv(DATA_FILE, usecols=["timestamp", "p_recall"], chunksize=1_000_000):
    rows += len(chunk)
    p_total += chunk["p_recall"].sum()
    p_one += (chunk["p_recall"] == 1).sum()
    p_zero += (chunk["p_recall"] == 0).sum()
    blocks.append((chunk["timestamp"].min(), chunk["timestamp"].max()))

print("total rows:", f"{rows:,}")
print("mean p_recall:", round(p_total / rows, 3))
print("share with p_recall exactly 1.0:", f"{p_one / rows:.2%}")
print("share with p_recall exactly 0.0:", f"{p_zero / rows:.2%}")

print("\nearliest and latest time in each block of 1,000,000 rows:")
for i, (start, end) in enumerate(blocks):
    print(i, pd.to_datetime(start, unit="s"), "to", pd.to_datetime(end, unit="s"))
