"""Why did one HLR run miss the paper so badly? Retrain with several random seeds.

The seed list was fixed before looking at these results: seeds 1 to 5, plus 2016
(the seed that failed in the main run). Run it from this folder with:
    .venv/bin/python investigate_hlr.py hlr
    .venv/bin/python investigate_hlr.py hlr-lex
"""

import csv
import os
import random
import sys
import time

import numpy as np
from scipy.stats import spearmanr

import experiment_py3 as exp
from evaluate import proc_auc

DATA_FILE = "data/settles.acl16.learning_traces.13m.csv.gz"
SEEDS = [2016, 1, 2, 3, 4, 5]
RUNS_FILE = "hlr_seed_runs.csv"
PATHS_FILE = "hlr_seed_paths.csv"


def append_row(path, row):
    is_new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def train_and_record(model, trainset, variant, seed):
    """The same steps as model.train, also noting the weights as training goes."""
    random.shuffle(trainset)
    checkpoints = {10**k * m for k in range(2, 8) for m in (1, 2, 5)}
    for step, inst in enumerate(trainset, start=1):
        model.train_update(inst)
        if step in checkpoints:
            row = {"variant": variant, "seed": seed, "step": step}
            row.update({k: round(model.weights[k], 4) for k in ("right", "wrong", "bias")})
            append_row(PATHS_FILE, row)


def score(model, testset):
    predictions = [model.predict(inst) for inst in testset]
    p = np.array([inst.p for inst in testset])
    h = np.array([inst.h for inst in testset])
    pp = np.array([pair[0] for pair in predictions])
    hh = np.array([pair[1] for pair in predictions])
    return {
        "mae": round(np.abs(p - pp).mean(), 4),
        "auc": round(proc_auc(np.round(p).astype(int), pp), 4),
        "cor_h": round(spearmanr(h, hh).correlation, 4),
        "median_predicted_h": round(np.median(hh), 2),
    }


if __name__ == "__main__":
    variant = sys.argv[1]
    trainset, testset = exp.read_data(DATA_FILE, "hlr", omit_lexemes=variant == "hlr-lex")
    original_order = list(trainset)

    for seed in SEEDS:
        start = time.time()
        random.seed(seed)
        model = exp.SpacedRepetitionModel(method="hlr")
        train_and_record(model, list(original_order), variant, seed)
        row = {"variant": variant, "seed": seed}
        row.update(score(model, testset))
        row.update({k: round(model.weights[k], 3) for k in ("right", "wrong", "bias")})
        row["minutes"] = round((time.time() - start) / 60, 1)
        append_row(RUNS_FILE, row)
        print(row, flush=True)
        if seed == 1:
            model.dump_weights(f"results/{variant}.seed1.weights")

    # Skip Python's slow memory cleanup, which can take 30+ minutes after a shuffle.
    sys.stdout.flush()
    os._exit(0)
