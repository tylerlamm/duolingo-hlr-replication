# What I changed from Duolingo's code

Duolingo's original code is in `halflife-regression/` (commit `0041df0`, 2017-12-14) and is left untouched. My edited copy is `experiment_py3.py`. Run `diff halflife-regression/experiment.py experiment_py3.py` to see every line.

## experiment.py → experiment_py3.py

| # | Change | Why |
| --- | --- | --- |
| 1 | Added `from sys import intern` | `intern` is no longer a built-in in Python 3 |
| 2 | `gzip.open(input_file, 'rb')` → `'rt'` | Python 3's CSV reader needs text, not bytes (the error in GitHub issue #8) |
| 3 | `open(input_file, 'rb')` → `'r'` | Same, for uncompressed files |
| 4 | `self.weights.iteritems()` → `.items()` | `iteritems` was removed in Python 3 |
| 5 | `vars(args).iteritems()` → `.items()` | Same |
| 6–8 | Three `open(fname, 'wb')` → `'w'` | These write text, which Python 3 won't send to a binary file |
| 9 | Added `random.seed(...)` before training | The original sets no seed, so every run shuffles the training data differently and can't be repeated |
| 10 | Added a `-seed` option (default 2016) | To rerun with other shuffle orders. The default keeps `run_all.sh`'s original runs repeatable |
| 11 | Added a `-lrate` option (default 0.001, Duolingo's value) | To test whether a smaller learning rate stops the seed 2016 failure |
| 12 | Output file names get `.seedN` / `.lrateX` when those options aren't the default | So extra runs don't overwrite the main results |

Changes 1–8 are only what Python 3 needs. None of them change the math.

## evaluation.r → evaluate.py

`evaluation.r` scores the predictions in R, which I don't have, so `evaluate.py` does the same steps in Python:

- MAE: the mean of |p − p̂|.
- AUC: recall rounded to 0 or 1 (0.5 rounds to 0, as in R), then the chance a recalled row scores higher than a not-recalled one. Like R's `pROC`, it flips the direction when the not-recalled rows score higher. That flip is why LR's AUC comes out as 0.513 rather than 0.487.
- Half-life correlation: real Spearman (`method='s'` in the R code).

`article_checks.py` checks these against independent code: SciPy's Mann-Whitney U for AUC and Duolingo's own `mae()` for MAE. Across all 8 prediction files, the largest difference is about 2 × 10⁻¹² (see `article_checks.txt`).

## A labeling bug in the original code (not changed)

`experiment.py` has a function called `spearmanr`, but it computes Pearson correlation (it never ranks the values). It's only used for the numbers the script prints while training. The paper's half-life correlation (0.201) matches real Spearman from `evaluation.r`, not this function. For seed 1: the function prints 0.2023, SciPy's Pearson is 0.2023, and real Spearman is 0.2004.
