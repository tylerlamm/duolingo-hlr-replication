# Session 1 notes

Paper: Settles & Meeder (2016), "A Trainable Spaced Repetition Model for Language Learning."

## What we did

1. Created a Python 3.9.6 virtual environment and installed pandas 2.3.3 (exact versions are in `requirements.txt`).
2. Wrote a `.gitignore` that excludes the data, and a README with setup steps.
3. Cloned Duolingo's code into `halflife-regression/` (latest commit `0041df0`, 2017-12-14).
4. Downloaded the dataset from Harvard Dataverse. The MD5 checksum matched the published one (`0a1cae5eb7ad4b0bd9c0de91d74fcced`), so the copy is exact.
5. Loaded the first 100,000 rows with pandas and checked them (`explore_sample.py`).
6. Read two columns of the full file to compare it with the sample (`check_full_file.py`).
7. Worked through the two HLR formulas on a real row.

No model was trained.

## What each column means

Each row is one student practicing one word during one lesson or practice session.

| Column | Meaning | Example (row 142) |
| --- | --- | --- |
| `p_recall` | Share of this session's exercises where the student got the word right | 0.5 |
| `timestamp` | When the session happened, in seconds since 1 Jan 1970 (a "UNIX timestamp") | 1362082525 (28 Feb 2013, 20:15 UTC) |
| `delta` | Seconds since the student last saw this word | 94019 (about 1.09 days) |
| `user_id` | Anonymous student ID | u:hX-p |
| `learning_language` | Language being learned | en (English) |
| `ui_language` | Language the app is displayed in, probably the student's native language | it (Italian) |
| `lexeme_id` | Duolingo's internal ID for the word | e296b8e7... |
| `lexeme_string` | The word and its grammar tags | boys/boy\<n\>\<pl\> (the form "boys", root "boy", noun, plural) |
| `history_seen` | Times the student saw this word before this session | 45 |
| `history_correct` | Times they got it right before this session | 38 |
| `session_seen` | Times they saw the word in this session | 2 |
| `session_correct` | Times they got it right in this session | 1 |

## The two formulas

**Formula 1, the forgetting curve:** p = 2^(-Δ/h)

- p: probability of remembering the word
- Δ: time since the last practice, in days
- h: half-life, the time it takes for the chance of remembering to fall to 50%

**Formula 2, the half-life estimate:** ĥ = 2^(Θ·x)

- x: the features, which are numbers describing this student and word
- Θ: the weights, which say how much each feature matters. Training is the process of finding these.
- Θ·x: multiply each weight by its feature and add the results

**Real example: row 142, an Italian speaker learning "boys"**

Formula 1, working backward from what happened: p = 0.5 and Δ = 1.0882 days. Rearranging gives h = -Δ / log2(p) = 1.0882 days. This makes sense: the student scored 50% after 1.09 days, so the half-life is about 1.09 days.

Formula 2: the student has 38 right and 7 wrong before this session. Duolingo's code uses these features:

- x_right = √(1 + 38) = 6.2450
- x_wrong = √(1 + 7) = 2.8284
- x_bias = 1
- x_word = 1

Predictions with two sets of weights (no real, trained weights exist yet):

| Weights | Θ·x | Predicted half-life | Predicted p | Actual p |
| --- | --- | --- | --- | --- |
| All 0 (where training starts in Duolingo's code) | 0 | 1.00 days | 0.4704 | 0.5 |
| Invented: right 0.5, wrong -0.5, bias 1.0, word 0.2 | 2.9083 | 7.51 days | 0.9044 | 0.5 |

The invented weights only demonstrate the arithmetic and are not findings. The all-zero prediction being close to the real answer is a coincidence, because this gap happens to be about 1 day.

## What surprised us

- **The first 100,000 rows are not a random sample.** They cover about 3 hours on 28 Feb 2013 (18:28 to 21:37 UTC), from 2,783 students. The full file covers about 12 days (28 Feb to 12 Mar 2013). The overall recall numbers are still close, as shown below.
- **The file is "13 million" rows, rounded up.** The exact count is 12,854,226.
- **Students almost always get the word right.** This is why predicting recall is hard: most of the answers are the same.

| Measure | First 100,000 rows | Full file |
| --- | --- | --- |
| Mean `p_recall` | 0.898 | 0.896 |
| `p_recall` exactly 1.0 | 84.59% | 83.89% |
| `p_recall` exactly 0.0 | 7.07% | 7.05% |

- **Formula 1 breaks when p = 1.** log2(1) = 0, which means dividing by zero. Duolingo's code limits p to between 0.0001 and 0.9999, and h to between 15 minutes and 274 days. Row 0 would get a half-life of about 2.2 million days without the 274-day limit.
- **These limits affect a lot of rows.** In the sample, 50.81% of rows have a half-life stuck at the 274-day maximum and 4.30% at the 15-minute minimum. So the "true" half-life in much of the data is more of a rough stand-in than a measurement. The paper itself calls half-life a "hypothetical construct."
- **Many reviews are very close together.** A quarter of the sample's rows have a gap of about 9 minutes or less, while the longest gap is 379 days.
- **The columns matched the README.** In the sample, `p_recall` always equals `session_correct / session_seen`, and no column has missing values.

## Differences between the paper and the code

These come from reading the code, not from running it.

- **Python version:** `experiment.py` is written for Python 2 (it uses `iteritems` and the built-in `intern`). It will probably need changes to run on Python 3, which is what this project uses.
- **Features:** Table 1 in the paper shows raw counts, and a footnote says square roots worked better. The code uses √(1 + count), and it does not use the `xn` total-count feature from Table 1.
- **Correlation:** the Python function named `spearmanr` actually calculates a Pearson correlation, because it never converts values to ranks. `evaluation.r` does use a real Spearman correlation (`method='s'`), so use that when comparing with the paper's half-life correlations.
- **Train/test split:** the code uses the first 90% of rows for training and the last 10% for testing, without shuffling first. The file is roughly in time order, so the test set is mostly later in time than the training set.

## Open question

Footnote 7 of the paper gives a mean recall of p̄ = 0.859, but we got 0.896 across the full file. We don't know why yet. The paper's number may be calculated differently, for example only on the test set or per exercise instead of per row. We should check this before training.

## What broke

- **The PDF wouldn't open with the tool we tried first**, because a helper program (`pdftoppm`) wasn't installed. We used `pypdf` in a temporary folder to extract the text instead. Extraction scrambles some math: the half-life equation came out as "h = −∆log2(p)", when the code shows it's h = -Δ / log2(p). Check equations against the original PDF.
- **Our first example row was a bad choice.** Row 3 has a 320-day gap, so the 274-day limit kicked in and the formula didn't check out (0.4451 instead of 0.5). We switched to a row with a 1 to 30 day gap.
- **A small shell mistake:** `echo ====` gives an error in zsh, the Mac's default terminal shell, which treats `=` specially.
