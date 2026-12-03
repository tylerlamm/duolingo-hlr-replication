# Replicating Half-Life Regression

A school project replicating Settles & Meeder (2016), "A Trainable Spaced Repetition Model for Language Learning" ([paper](https://www.aclweb.org/anthology/P16-1174), DOI 10.18653/v1/P16-1174).

Half-life regression (HLR) predicts how likely a student is to remember a word, based on how long it has been since they last practiced it and how they have done with it before.

**Status:** all 23 numbers in the paper's Table 2 came out within 0.001 of the published values ([table2.md](table2.md)). One shuffle order (seed 2016) makes HLR fail; see [shuffle_runs.csv](shuffle_runs.csv). See [notes.md](notes.md) for the full write-up notes and [CHANGES.md](CHANGES.md) for every change made to Duolingo's code.

Tested with Python 3.9.6 on macOS on an Apple M4 Pro with 24 GB RAM. Each full training run needs about 13 GB of memory.

## What's in this folder

| Path | What it is |
| --- | --- |
| `explore_sample.py` | Loads 100,000 rows, checks them, and works through the HLR formulas on a real row |
| `check_full_file.py` | Reads two columns of the full dataset to compare it with the sample |
| `experiment_py3.py` | Duolingo's code with the small changes it needs for Python 3 |
| `run_all.sh` | Trains all 8 methods with seed 2016 (very slow: about 4 hours) |
| `evaluate.py` | Scores the predictions the way `evaluation.r` does |
| `investigate_hlr.py` | Retrains HLR with chosen seeds or learning rates (about 3 minutes per run, plus 2 minutes to load) |
| `compare_and_chart.py` | Builds the comparison with the paper (`comparison_table.csv`, `table2.md`) and two charts |
| `article_checks.py` | Checks the numbers the article quotes: baselines, the "boys" row, scoring vs SciPy, Pearson vs Spearman, the failed run (`article_checks.txt`) |
| `make_figures.py` | Draws the article figures and formula images into `figures/`, and writes `shuffle_runs.csv` |
| `table2.md` | All 23 numbers in the paper's Table 2 next to ours |
| `shuffle_runs.csv` | Every plain HLR training run, one row per seed |
| `hlr_lrate_runs.csv` | Seed 2016 rerun with a smaller learning rate |
| `CHANGES.md` | Every change made to Duolingo's code, and why |
| `notes.md` | Notes for the write-up |
| `requirements.txt` | The exact Python packages used |
| `halflife-regression/` | Duolingo's code and the paper (not tracked by git, see below) |
| `data/` | The dataset (not tracked by git, see below) |

## Setup

These commands are for a Mac, run from this folder.

```bash
# 1. Create the virtual environment and install the packages
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 2. Get Duolingo's code
git clone https://github.com/duolingo/halflife-regression.git

# 3. Download the dataset (361 MB)
mkdir -p data
curl -fL -o data/settles.acl16.learning_traces.13m.csv.gz \
  "https://dataverse.harvard.edu/api/access/datafile/3091087"

# 4. Check the download. The result should be 0a1cae5eb7ad4b0bd9c0de91d74fcced
md5 data/settles.acl16.learning_traces.13m.csv.gz
```

To download by hand instead, open the [dataset page](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/N8XJME), download `settles.acl16.learning_traces.13m.csv.gz`, and move it into `data/` without unzipping it.

## Running the scripts

```bash
.venv/bin/python explore_sample.py
.venv/bin/python check_full_file.py

# Full replication, in this order
./run_all.sh                                                 # about 4 hours
.venv/bin/python evaluate.py
.venv/bin/python investigate_hlr.py hlr                      # seeds 2016 and 1-5
.venv/bin/python investigate_hlr.py hlr-lex
.venv/bin/python investigate_hlr.py hlr --seeds 6 7 8 9 10
.venv/bin/python investigate_hlr.py hlr --seeds 2016 --lrate 0.0005
.venv/bin/python compare_and_chart.py
.venv/bin/python article_checks.py
.venv/bin/python make_figures.py
```

To train one model with a different shuffle or learning rate:

```bash
.venv/bin/python experiment_py3.py -m hlr -seed 1 data/settles.acl16.learning_traces.13m.csv.gz
```

## Seeds

Duolingo's code sets no random seed, so every run shuffles the training data differently. `experiment_py3.py` adds a `-seed` option (default 2016). Of the 11 HLR seeds tried (2016 and 1 to 10), two give a bad shuffle: seed 2016 (MAE 0.385) and seed 9 (MAE 0.577), against the paper's 0.128. Rerunning seed 9 through `experiment_py3.py -seed 9` gave exactly the same failure (MAE 0.577, same weights), so the failure comes from the shuffle order, not chance. Rerunning seed 2016 with half the learning rate (`-lrate 0.0005`) brings it back to 0.129 (`hlr_lrate_runs.csv`). The HLR rows in `table2.md` are the median across all 11 seeds, failures included.

## Credit

The data and the code in `halflife-regression/` are from Duolingo (MIT License), which asks that you cite the paper when using them.
