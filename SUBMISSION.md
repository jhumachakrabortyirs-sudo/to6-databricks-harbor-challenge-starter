# Report to the Harbor examination group

Complete this file in Databricks, at the root of your public fork of the Harbor starter. Keep its README.md as the task's navigation page. Write for the group's
manager; name the notebook section or export that holds each number. To hand in, commit and
push this file, `notebook.py` and your exports in `outputs/` to your fork's `main`, then submit
your fork's base URL, `main` and the final commit SHA in Classroom
([START_HERE.md](START_HERE.md), step 4).

## The group's result

`exam_result` records the result of a **closed** examination: `change` (the examination changed the
tax) or `no change`. An empty value means the examination had not closed, so it is neither outcome
and those 210 returns are left out (notebook section 1).

| Tax year | Not closed | change | no change |
| --- | --- | --- | --- |
| 2020 | 50 | 62 | 588 |
| 2021 | 50 | 77 | 573 |
| 2022 | 50 | 53 | 647 |
| 2023 | 60 | 95 | 905 |

Eligible returns: 2,000 to learn from (2020-2022, 192 changes) and 1,000 to judge on (2023, 95
changes). The majority class learned on 2020-2022 is `no change`; predicting it for every eligible
2023 return gives **accuracy 0.905**, the accuracy every candidate must beat. It finds no changed return.

## What the model learns from

All kept features are known when a new return is filed, before anyone selects it (notebook section 2):

| Feature | Source field | Reason | Timing |
| --- | --- | --- | --- |
| wages_amt | wages_amt | reported income level | Form 1040 body, when filed |
| wages_prior_year_amt | wages_prior_year_amt | the filer's own earlier wages as a reference | previous year's Form 1040 |
| wages_change_amt | wages_amt - wages_prior_year_amt | a sharp drop in reported wages | derived from two fields known when filed |
| agi_amt | agi_amt | overall income after adjustments | Form 1040 body, when filed |
| deduction_amt | deduction_amt | large deductions are a common source of changes | Form 1040 body, when filed |
| total_tax_amt | total_tax_amt | the tax an examination can change | Form 1040 body, when filed |
| withholding_amt | withholding_amt, empty set to 0 | withholding relative to tax | Form 1040 body, when filed |
| withholding_missing | withholding_amt is empty | keeps a missing amount apart from a true zero | the extract, when filed |
| prior_year_amended | prior_year_amended | earlier reporting was corrected | filing records, before this return is filed |

Left out: `return_id` (identifier), `tax_year` (constant in the list year), `filer_zip` (where the filer lives, rule 2), `posted_adjustment_amt` (written when a case closes: nonzero on 99.3% of change returns, 0% of no-change returns and none of 2024, so it leaks the result), `synthetic_group` (rule 3), `exam_result` (the label).

Empty withholding: the amount is set to 0 and `withholding_missing` is set to 1, so a missing amount
and a true zero stay different (train 157 empty / 92 true zero; 2023 100 / 46; 2024 49 / 28). No step
is fitted to the data except the models' own scaler, which is fitted on 2020-2022 only.

## Two candidates, from the record

Both runs are in the experiment and in `outputs/runs.csv`; notebook section 3 reads them back from MLflow and compares them beside the baseline. Each recorded its
model settings, the split (`train_years` 2020-2022, `holdout_year` 2023), the measure, accuracy, F1
and ROC AUC, and the final-flag `tn`, `fp`, `fn`, `tp`, `precision`, `recall`.

| Run name | Run ID | Model | Accuracy (0.5 score) | ROC AUC |
| --- | --- | --- | --- | --- |
| logistic_regression | 76f8d7c2c92b42caaf0ec845567681a2 | StandardScaler + LogisticRegression | 0.911 | 0.815 |
| decision_tree | 3f032f2f7f4a4df4bb21f11ded6b1b6e | DecisionTreeClassifier, depth 6, leaf 20 | 0.909 | 0.802 |

Both beat the 0.905 baseline, but only just: accuracy is dominated by the 905 no-change returns, so
the candidates are compared on the list they produce at capacity (next section).

## Which error costs more for this group, and the list

**For Harbor a missed change (a false negative) costs more.** Examiner time for 4 returns in 100 is
already staffed, so a list slot left empty saves no examiner hours, while every changed return nobody
opens leaves the tax as filed and is counted as missed in the director's yearly report. So the list
uses the full capacity, and the candidate is the one that finds the most changes within it; at a
fixed list length that also gives the fewest no-change examinations.

Final 2023 flags at capacity, 40 of 1,000 eligible returns (notebook section 4, `outputs/holdout_predictions.csv`):

| Candidate | TN | FP | FN | TP | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 889 | 16 | 71 | 24 | 0.600 | 0.253 |
| decision_tree | 889 | 16 | 71 | 24 | 0.600 | 0.253 |

A shorter list would cut no-change examinations but miss more changes: for logistic regression,
10 flags give 4 FP and 89 FN; 20 give 8 FP and 83 FN; 30 give 10 FP and 75 FN; 40 give 16 FP and 71 FN.
By the sentence above, the full 40 is kept.

**Chosen: logistic_regression (run 76f8d7c2c92b42caaf0ec845567681a2), at the capacity threshold.**
The two candidates tie on every count. The tree's capacity cut falls on 22 returns that share one
score (0.6944), so which 19 of them it lists depends only on the tie rule; the logistic regression's
cut has one return at its score. Its ranking is therefore the one the group can defend.

Capacity is 4 for every 100 scored: 40 on the 1,000 eligible 2023 returns and 20 on the 500 2024 returns.
Tie rule: score high to low, then `return_id` ascending; the list never holds more than capacity.
Returns tied at the cut beyond capacity are not listed; the group's examination lead chooses between
tied returns, and the notebook records `return_id` order as that choice.

The 2024 list holds **20 returns**, flagged `selected = 1` in `outputs/new_returns_list.csv`, from
HN-2024-0429 (score 0.831) to HN-2024-0064 (0.398).

### Checks from the submitted notebook

Produced by notebook section 1 (baseline) and section 4 (capacity), and displayed again in section 6.

| Baseline step | Tax years | Eligible rows | change | no change | Value |
| --- | --- | --- | --- | --- | --- |
| learn majority class | 2020-2022 | 2000 | 192 | 1808 | majority = no change |
| measure baseline accuracy | 2023 | 1000 | 95 | 905 | accuracy = 0.9050 |

| Batch | Batch size | Capacity | Capacity cutoff | Above cutoff | Equal to cutoff | Flagged |
| --- | --- | --- | --- | --- | --- | --- |
| 2023 holdout: logistic_regression | 1000 | 40 | 0.37466629491347114 | 39 | 1 | 40 |
| 2023 holdout: decision_tree | 1000 | 40 | 0.6944444444444444 | 21 | 22 | 40 |
| 2024 new: logistic_regression | 500 | 20 | 0.3983694286056027 | 19 | 1 | 20 |

These values agree with both prediction exports and with the notebook's decision, and notebook section 6
checks this by reading the exports back. In `outputs/holdout_predictions.csv`, each run ID has 1,000 rows
and exactly 40 with `selected = 1`, and their flags and `actual_change` give the TN/FP/FN/TP, precision and
recall reported above and recorded in `outputs/runs.csv`. For the logistic regression the 40th score is the
cutoff 0.37466629491347114; for the decision tree the 21 returns above 0.6944444444444444 are all selected,
plus the first 19 of the 22 tied at that score in `return_id` order. In `outputs/new_returns_list.csv` the
20th row's score, 0.3983694286056027, equals the 2024 cutoff, and the first 20 rows, from HN-2024-0429 to
HN-2024-0064, are the only ones with `selected = 1`.

## Why a return is on the list

**HN-2024-0429** (score 0.831; contributions in log-odds from notebook section 5). Its score rose
most because reported wages fell by 47,580 from the previous year (+1.35), its adjusted gross
income of 19,230 is far below the training median of 63,670 (+1.16), and its deduction of 48,530 is
about twice the median (+1.12), with a previous-year amendment adding a little (+0.40). These say only
what moved the score, not that anything on the return is wrong; whether to open it is the examiner's decision.

## Groups A and B

Chosen candidate's final flags on the same 1,000 eligible 2023 returns (notebook section 5, `outputs/group_rates_2023.csv`):

| Group | Selected / eligible | Selection rate | Actual change rate |
| --- | --- | --- | --- |
| A | 28 / 663 | 4.22% | 9.80% |
| B | 12 / 337 | 3.56% | 8.90% |

Gap: **0.66 percentage points** (A higher). The list takes a slightly larger share of group A, whose
closed returns also changed slightly more often; of the selected returns, 21 of 28 in A and 3 of 12 in B
had a change. This is a result that needs a reason: the comparison alone cannot tell Harbor what caused
the difference, the groups are small (12 selections in B), and the model never sees `synthetic_group`.

## Two tasks: trained model or prompting

### The cover-sheet summary

**Prompting.** Harbor keeps no past summaries marked good or bad, so there is nothing to train or
measure a trained model on; building that labelled set would cost months of examiner time. Prompting
an approved model inside the platform costs little to build and run, and case data stays under the
course's data-handling rules (no taxpayer data sent outside approved services). A wrong summary could
mislead whoever reads the cover sheet, so **the examiner who worked the case reads and corrects every
summary before it goes on the sheet**; it is a draft, never the record.

### Letters about paying over time, sent to one of three teams

**Trained model.** The mail room has 6,000 past letters each marked with the team that answered it,
which is enough to train a three-class text classifier and to measure its accuracy on held-out
letters before use. At about 40 letters a week it is cheap to run, and it needs no per-letter prompt
cost. A wrong answer only delays a letter until the wrong team sends it on, so the harm is small and
recoverable. **Mail-room staff check** letters the model is unsure about, and teams report misrouted
letters so accuracy is tracked.

## Files and limits

Files for this report: `outputs/runs.csv`, `outputs/holdout_predictions.csv`,
`outputs/new_returns_list.csv` and `outputs/group_rates_2023.csv`.

* Notebook source commit SHA: 8e8178df462df530ba5eba53b7a3de57ed5d50c4 (`notebook.py` committed before the evidence run; the exports and this report come from that run).
* Chosen MLflow run ID: 76f8d7c2c92b42caaf0ec845567681a2 (logistic_regression); other candidate 3f032f2f7f4a4df4bb21f11ded6b1b6e (decision_tree). Run IDs change on a replay; match by run name.
* Inputs: `training.to6_challenge4_inputs.closed_returns` version 34, `training.to6_challenge4_inputs.new_returns` version 13 (read with `versionAsOf`).
* Versions: Python 3.12.3, scikit-learn 1.7.2, MLflow 3.12.0, SHAP 0.49.1, pandas 2.3.3, NumPy 2.3.4, on serverless compute.
* Seeds and order: `random_state=42` for both models; input rows sorted by `return_id`; tie rule score descending then `return_id` ascending.
* To regenerate: attach the assigned serverless Python 3.12 environment, run the notebook top to bottom (the `%pip install shap==0.49.1` cell, restart, then every cell); the three CSVs are written to `outputs/` beside the notebook by section 4, and section 6 checks them.
* Not checked: what caused the A/B gap; how the model performs on 2024 results, which do not exist yet. Precision and recall are logged only once, from the final capacity flags in section 4.
