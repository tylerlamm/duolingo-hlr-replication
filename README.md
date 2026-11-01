# Replicating Half-Life Regression

A school project replicating Settles & Meeder (2016), "A Trainable Spaced Repetition Model for Language Learning" ([paper](https://www.aclweb.org/anthology/P16-1174), DOI 10.18653/v1/P16-1174).

Half-life regression (HLR) predicts how likely a student is to remember a word, based on how long it has been since they last practiced it and how they have done with it before.

**Status:** setup and data exploration only. No model has been trained yet. See [notes.md](notes.md) for what has been done so far.

## What's in this folder

| Path | What it is |
| --- | --- |
| `explore_sample.py` | Loads 100,000 rows, checks them, and works through the HLR formulas on a real row |
| `check_full_file.py` | Reads two columns of the full dataset to compare it with the sample |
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
```

## Credit

The data and the code in `halflife-regression/` are from Duolingo (MIT License), which asks that you cite the paper when using them.
