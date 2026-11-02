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

# Session 2 notes

**Main result:** with Duolingo's code on Python 3, all 23 of the paper's Table 2 values that we recomputed came within 0.001 of the published number. The two main HLR rows only match when training avoids a rare failure, described below.

## The model in plain language (paper Sections 3 and 4)

**Section 3, the model.** Memory fades on a curve (formula 1, p = 2^(-Δ/h)), and each word has a half-life for each student. Half-life is estimated from features (formula 2, ĥ = 2^(Θ·x)): past right answers, past wrong answers, a starting value (the bias), and optionally which word it is. Training adjusts the weights Θ to reduce three things at once:

- the error in predicted recall, (p - p̂)²
- the error in predicted half-life, α(h - ĥ)²
- the size of the weights, λ‖Θ‖², which discourages extreme values

The older Leitner and Pimsleur methods are the same formula with fixed, hand-picked weights instead of learned ones.

**Section 4, the results.** The authors tested on the last 10% of 12.9 million rows, collected over two weeks.

- HLR had the lowest error, and at least 45% less than Leitner, which Duolingo was using at the time.
- Removing the half-life part of the training goal more than doubled the error.
- Knowing which word it was barely helped.
- Leitner had the highest AUC, slightly above HLR.
- In live tests, HLR replacing Leitner changed lessons and overall activity by only +0.3% each (not statistically significant) and reduced practice by 7.3%.
- Later, HLR without word features beat HLR with them, raising next-day return on any activity by 12%. Word features had caused overfitting: some words decayed too quickly no matter how much students practiced.

## The paper's Table 2 (the numbers to match)

Arrows show which direction is better. An asterisk in the paper marks statistical significance (p < 0.001). The PDF text extraction doesn't preserve which values are bold.

| Method | MAE ↓ | AUC ↑ | Half-life correlation ↑ |
| --- | --- | --- | --- |
| HLR | 0.128* | 0.538* | 0.201* |
| HLR -lex | 0.128* | 0.537* | 0.160* |
| HLR -h | 0.350 | 0.528* | -0.143* |
| HLR -lex -h | 0.350 | 0.528* | -0.142* |
| Leitner | 0.235 | 0.542* | -0.098* |
| Pimsleur | 0.445 | 0.510* | -0.132* |
| LR | 0.211 | 0.513* | n/a |
| LR -lex | 0.212 | 0.514* | n/a |
| Constant p̄ = 0.859 | 0.175 | n/a | n/a |

"-lex" means no word features, and "-h" means no half-life term in training.

## MAE and AUC, with examples from our data

Predictions here are from HLR with seed 1.

**MAE (mean absolute error)** is how far off the predictions are, on average. Lower is better.

| Word | Actual p | Predicted p | Error |
| --- | --- | --- | --- |
| boys (row 142, a training row) | 0.5 | 0.994 | 0.494 |
| indispensable (test row) | 1.0 | 0.872 | 0.128 |
| véritable (test row) | 0.0 | 0.890 | 0.890 |

The MAE of these three rows is (0.494 + 0.128 + 0.890) / 3 = 0.504. Across the whole test set it's 0.129.

**AUC (area under the ROC curve)** asks: take one row where the student recalled the word and one where they didn't. How often does the model give the recalled one the higher score? 0.5 is a coin flip and 1.0 is perfect. Above, the model gave recalled "indispensable" 0.872 and not-recalled "véritable" 0.890, so it got that pair wrong. HLR's AUC of 0.538 means it gets about 54% of such pairs right, ties counted as half. That's only slightly better than chance.

MAE measures how close the numbers are, and AUC measures whether the order is right. A model can do well on one and badly on the other: Leitner has the best AUC but a worse MAE than HLR.

## Footnote 7: 0.859 vs our 0.896

**Conclusion: 0.859 doesn't describe the released data, and it isn't the constant behind Table 2's 0.175. Its origin is unknown.** The most likely source is an older value from Duolingo's unreleased code, but that's our inference and isn't proven.

- Table 2 says a constant prediction scores MAE 0.175. On the test set, a constant of 0.859 scores 0.199, while our training mean of 0.896 scores 0.174. A constant near 0.895 would give 0.175.
- Every other Table 2 number reproduces, so we appear to have the same test data.
- We couldn't produce 0.859 from the data with any of these:

| Way of computing mean recall | Result |
| --- | --- |
| Row average (all, train, or test) | 0.896 |
| Weighted by exercises | 0.9045 |
| Past history, weighted | 0.880 |
| Past history, smoothed (right+2)/(seen+4) | 0.746 |
| Gaps of 30+ days only | 0.869 |
| Lowest single language (French) | 0.883 |

- Burr Settles replied on [GitHub issue #1](https://github.com/duolingo/halflife-regression/issues/1) that the 0.175 came from "research-grade pre-release code." They said 0.859 gives 0.1996 on the whole file and that the published value is for the test set only. We measured the test set, and it gives 0.1994, so that explanation doesn't account for the gap.

## Getting experiment.py running on Python 3

Our copy is `experiment_py3.py`. Duolingo's original is unchanged.

| # | Change | Why |
| --- | --- | --- |
| 1 | Added `from sys import intern` | `intern` is no longer a built-in in Python 3 |
| 2 | `gzip.open(input_file, 'rb')` to `'rt'` | Python 3's CSV reader needs text, not bytes (the error in GitHub issue #8) |
| 3 | `open(input_file, 'rb')` to `'r'` | Same, for uncompressed files |
| 4 | `self.weights.iteritems()` to `.items()` | `iteritems` was removed in Python 3 |
| 5 | `vars(args).iteritems()` to `.items()` | Same |
| 6 to 8 | Three `open(fname, 'wb')` to `'w'` | These write text, which Python 3 won't send to a binary file |
| 9 | Added `random.seed(2016)` | Makes runs repeatable. Not needed for Python 3 |

**Warning:** change 9 is what exposed the failure below. `run_all.sh` still uses seed 2016, so its `results_table.csv` has the failed HLR rows. `compare_and_chart.py` replaces those with medians across seeds. We kept it this way so the record of what happened stays accurate.

## Our numbers next to the paper's

We used the paper's split: the first 90% for training (11,568,803 rows) and the last 10% for testing (1,285,423 rows). Scoring follows `evaluation.r`, rewritten in Python (`evaluate.py`), because R isn't installed. That means we did not run `evaluation.r` itself. HLR and HLR -lex are medians across six seeds. The difference columns are in `comparison_table.csv`.

| Method | MAE (ours / paper) | AUC (ours / paper) | Half-life correlation (ours / paper) |
| --- | --- | --- | --- |
| HLR | 0.129 / 0.128 | 0.538 / 0.538 | 0.200 / 0.201 |
| HLR -lex | 0.129 / 0.128 | 0.538 / 0.537 | 0.161 / 0.160 |
| HLR -h | 0.350 / 0.350 | 0.528 / 0.528 | -0.143 / -0.143 |
| HLR -lex -h | 0.350 / 0.350 | 0.528 / 0.528 | -0.142 / -0.142 |
| Leitner | 0.235 / 0.235 | 0.542 / 0.542 | -0.098 / -0.098 |
| Pimsleur | 0.445 / 0.445 | 0.510 / 0.510 | -0.132 / -0.132 |
| LR | 0.211 / 0.211 | 0.513 / 0.513 | n/a |
| LR -lex | 0.211 / 0.212 | 0.515 / 0.514 | n/a |
| Constant | 0.174 / 0.175 (we used 0.896, not 0.859) | n/a | n/a |

Every value is within 0.001. Differences that small are about what random shuffling or rounding would produce.

## Investigating the HLR mismatch

Our first run gave HLR an MAE of 0.385 (paper: 0.128) and a half-life correlation of -0.120 (paper: 0.201).

**Cause: the seed we chose, 2016, gives a bad shuffle.** It isn't a Python 3 problem, since other seeds work on the same code.

| Run | HLR: MAE / correlation / bias | HLR -lex: MAE / correlation / bias |
| --- | --- | --- |
| Seed 2016 | 0.385 / -0.120 / 0.98 | 0.389 / -0.118 / 0.95 |
| Seed 1 | 0.129 / 0.200 / 7.35 | 0.129 / 0.161 / 7.54 |
| Seed 2 | 0.129 / 0.200 / 7.34 | 0.129 / 0.161 / 7.53 |
| Seed 3 | 0.129 / 0.200 / 7.35 | 0.129 / 0.161 / 7.54 |
| Seed 4 | 0.129 / 0.199 / 7.34 | 0.129 / 0.161 / 7.53 |
| Seed 5 | 0.129 / 0.201 / 7.34 | 0.129 / 0.161 / 7.53 |

An earlier HLR run with no shuffle also matched (MAE 0.128, correlation 0.200).

**What happens.** By step 1,000 of 11.5 million, seed 2016's `right` weight had crashed to -2.77 (seed 1: -0.36). The half-life term's update is proportional to the predicted half-life, so very short predictions produce very small updates, and the learning rate keeps shrinking. Seed 2016's bias had only reached 0.50 by step 10 million, while the other seeds reached about 7.3 by step 1 million. The weight paths are in `hlr_seed_paths.csv`. The weights are recorded, but the explanation of why the updates shrink comes from reading the update formula, and we didn't test it separately.

**Avoiding cherry-picking.** We fixed the seed list before running the sweep and kept seed 2016 in the median. All 10 fresh runs succeeded, 5 per variant. We can't give a reliable failure rate: seed 2016 was only in the sweep because it had already failed, and 10 runs is a small number. The failure looks uncommon, but it does exist. Settles wrote on [issue #3](https://github.com/duolingo/halflife-regression/issues/3) that results didn't vary more than 1%, which fits our normal runs but not seed 2016. The paper's rows without the half-life term (-h) matched on seed 2016, as you'd expect if this term causes the problem.

## Charts

- `chart_forgetting_curves.png`: the highest and lowest word weights among words with at least 5,000 training rows, for a student with 5 right and 1 wrong. German "isst" gets a half-life of 185 days, and English "eats" gets 102 days.
- `chart_method_error.png`: MAE for each method.

Don't over-read the first chart. The two words were learned by different groups of students, so this doesn't show that German is easier than English. The half-lives are also long partly because about half of the rows have a target half-life stuck at the 274-day cap (50.81% in the session 1 sample). They aren't direct measurements of how long people remember a word.

## What surprised us

- **A single seed can make a replication look like a failure.** Seed 2016 looked like a broken port, and it was the matching -h rows and the other seeds that showed otherwise.
- **Always predicting 1.0 beats HLR on MAE: 0.1045 vs 0.129.** Most answers are exactly 1.0, so the best single guess for MAE is 1.0, not the mean. The paper is correct that only HLR beats its baseline, but that baseline is the mean. HLR's average predicted p is about 0.96, so its low MAE partly comes from predicting close to 1.
- **LR's AUC may be flipped.** The raw AUC for LR is 0.487 and for LR -lex is 0.485, which is worse than a coin flip. The paper's 0.513 and 0.514 are about 1 minus those values. As we understand it, R's `pROC` picks the direction automatically, which would explain this. We couldn't confirm it without R, but the numbers fit. If so, the footnote calling these results better than chance should be read with that in mind.
- **Half-life correlation really is Spearman only in `evaluation.r`.** On the 200,000-row test run, the Python function named `spearmanr` printed -0.109, true Pearson was -0.109, and true Spearman was -0.137.
- **The `right` weight is close to 0**, and even negative for HLR -lex, so more correct answers barely change the half-life. Others noticed this too ([issue #7](https://github.com/duolingo/halflife-regression/issues/7)). Most of the prediction comes from the bias.
- **Small gaps between the paper and the code:** Pimsleur uses 2.35 and -16.46 in the code and 2.4 and -16.5 in the paper. Our Pimsleur results matched using the code's numbers.

## What broke

- **The main run took about 4 hours, when we estimated about 25 minutes.** We estimated from a 200,000-row test and didn't warn you when it ran over, even though you'd asked to be told first. Each run needs about 13 GB of memory. Training took only 1 to 4 minutes in the later seed runs, and output files were saved 30 to 40 minutes before each main training run "finished." Our best explanation is that Python was slowly clearing shuffled data from memory while the Mac used its disk as overflow. Evidence: exiting immediately removed the delay. We didn't measure the cleanup directly. `run_all.sh` will still be slow, and `investigate_hlr.py` skips the cleanup.
- **The background job reported exit code -1.** The script's own output showed `exit 0` and all 8 results were there, so the job tracker seems to have lost track of it.
- **The `*.csv` rule in `.gitignore` also hid our result tables.** We added exceptions for those files.
- **The `gh` GitHub tool isn't installed,** so we read the public issues using `curl` instead.
- **A chart label collided with a curve.** We found this by looking at the image, and moved the label.

## Who could give expert feedback

No one has been contacted.

1. **Burr Settles and Brendan Meeder, the paper's authors.** They can say best where 0.859 came from and whether the seed failure ever came up. Settles answered replication questions on the GitHub issues in 2017. Check their current contact details.
2. **Ahmed Fasih (GitHub: `fasiha`), author of the Ebisu spaced repetition library.** They analyzed this dataset's odd weights in [issue #7](https://github.com/duolingo/halflife-regression/issues/7), so they already know this exact problem. The name and link to Ebisu are from memory, so check them on their GitHub profile first.
3. **The Open Spaced Repetition group (FSRS contributors).** They build and compare modern spaced repetition models, so they could say how much HLR still matters and whether our always-predict-1.0 point is a known issue. This is also from memory, so check their GitHub first.
