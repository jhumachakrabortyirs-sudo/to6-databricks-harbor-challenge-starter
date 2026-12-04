# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "shap==0.49.1",
# ]
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# DBTITLE 1,Outcome 1: label, counts and baseline
# Outcome 1: know the group's result (rule 4: only a closed examination has a result)
import pandas as pd

# Pinned inputs (Delta time travel) and a fixed row order, for replay.
CLOSED_VERSION = 34
NEW_VERSION = 13
closed_all = (spark.read.option("versionAsOf", CLOSED_VERSION).table(CLOSED_TABLE)
              .toPandas().sort_values("return_id").reset_index(drop=True))
new_all = (spark.read.option("versionAsOf", NEW_VERSION).table(NEW_TABLE)
           .toPandas().sort_values("return_id").reset_index(drop=True))
assert closed_all["return_id"].is_unique and new_all["return_id"].is_unique

# What the label records: exam_result is the group's recorded result of a CLOSED examination,
# 'change' (the examination changed the tax) or 'no change'. Empty means the examination had not
# closed: neither outcome, so those rows are excluded from training, judging and the baseline.
result = closed_all["exam_result"].astype("string").str.strip().str.lower()
result = result.mask(result == "")  # treat empty strings as empty, like NULL
unexpected = set(result.dropna().unique()) - {"change", "no change"}
assert not unexpected, f"Unexpected exam_result values: {unexpected}"

print("Label values before training, all closed_returns rows (NaN = not closed):")
display(pd.crosstab(closed_all["tax_year"], result.fillna("(empty: not closed)"), margins=True))

eligible = closed_all[result.notna()].copy()
eligible["y"] = (result[result.notna()] == "change").astype(int)  # 1 = closed with change
print(f"Excluded (exam not closed): {result.isna().sum()} of {len(closed_all)} rows")

# Rule 5 split: learn 2020-2022, judge 2023. 2024 (new_returns) has no result.
train_df = eligible[eligible["tax_year"].between(2020, 2022)].reset_index(drop=True)
holdout_df = eligible[eligible["tax_year"] == 2023].reset_index(drop=True)
assert len(train_df) + len(holdout_df) == len(eligible)
assert set(new_all["tax_year"]) == {2024}

# Baseline: majority class learned on the eligible training years only, measured on eligible 2023.
majority_class = int(train_df["y"].mode()[0])
BASELINE_ACCURACY = float((holdout_df["y"] == majority_class).mean())
label_name = {1: "change", 0: "no change"}

baseline_check = pd.DataFrame([
    {"step": "learn majority class", "tax_years": "2020-2022", "eligible_rows": len(train_df),
     "change": int(train_df["y"].sum()), "no_change": int((1 - train_df["y"]).sum()),
     "value": f"majority = '{label_name[majority_class]}'"},
    {"step": "measure baseline accuracy", "tax_years": "2023", "eligible_rows": len(holdout_df),
     "change": int(holdout_df["y"].sum()), "no_change": int((1 - holdout_df["y"]).sum()),
     "value": f"accuracy = {BASELINE_ACCURACY:.4f}"},
])
display(baseline_check)
print(f"Every candidate must beat accuracy {BASELINE_ACCURACY:.4f} on the eligible 2023 returns "
      f"(always predicting '{label_name[majority_class]}', which finds no changed return).")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# DBTITLE 1,Outcome 2: features, exclusions and missing amounts
# Outcome 2: choose what the model may learn from (rules 1 to 3)
import numpy as np

# Each kept feature: source field, reason, timing (all known when a new return is scored).
FEATURE_DEFENCE = pd.DataFrame([
    ("wages_amt", "wages_amt", "reported income level; under-reported wages drive changes", "Form 1040 body, when filed"),
    ("wages_prior_year_amt", "wages_prior_year_amt", "filer's own earlier wages, a reference for this year", "previous year's Form 1040, before this return"),
    ("wages_change_amt", "wages_amt - wages_prior_year_amt", "a sharp drop in reported wages can signal omitted income", "derived row by row from two fields known when filed"),
    ("agi_amt", "agi_amt", "overall income after adjustments", "Form 1040 body, when filed"),
    ("deduction_amt", "deduction_amt", "large deductions are a common source of changes", "Form 1040 body, when filed"),
    ("total_tax_amt", "total_tax_amt", "tax as filed, the amount an examination can change", "Form 1040 body, when filed"),
    ("withholding_amt", "withholding_amt (empty -> 0)", "withholding relative to tax; value only where an amount exists", "Form 1040 body, when filed"),
    ("withholding_missing", "withholding_amt is empty", "keeps a missing amount apart from a true zero", "known from the extract when filed"),
    ("prior_year_amended", "prior_year_amended", "a past amendment shows earlier reporting was corrected", "filing records, before this year's return is filed"),
], columns=["feature", "source_field", "reason", "timing"])
FEATURES = FEATURE_DEFENCE["feature"].tolist()
display(FEATURE_DEFENCE)

LEFT_OUT = {
    "return_id": "an identifier, carries no signal",
    "tax_year": "constant within the list year; would only learn year-to-year drift",
    "filer_zip": "where the filer lives (rule 2)",
    "posted_adjustment_amt": "written when a case closes, after selection (rule 1): leaks the result",
    "synthetic_group": "for the question about groups only (rule 3)",
    "exam_result": "the label itself",
}
print("Left out: " + "; ".join(f"{c} ({why})" for c, why in LEFT_OUT.items()))


def build_features(df):
    """Row-by-row features only: nothing is fitted, so 2023 and 2024 never shape a step."""
    X = pd.DataFrame(index=df.index)
    for c in ["wages_amt", "wages_prior_year_amt", "agi_amt", "deduction_amt", "total_tax_amt"]:
        X[c] = df[c].astype(float)
    X["wages_change_amt"] = X["wages_amt"] - X["wages_prior_year_amt"]
    X["withholding_missing"] = df["withholding_amt"].isna().astype(int)
    X["withholding_amt"] = df["withholding_amt"].fillna(0.0).astype(float)
    X["prior_year_amended"] = df["prior_year_amended"].astype(int)
    return X[FEATURES]


X_train, y_train = build_features(train_df), train_df["y"].to_numpy()
X_holdout, y_holdout = build_features(holdout_df), holdout_df["y"].to_numpy()
X_new = build_features(new_all)

# Checks
forbidden = set(LEFT_OUT)
assert not forbidden & set(FEATURES), "a left-out column is a feature"
for name, X in [("train", X_train), ("holdout", X_holdout), ("new", X_new)]:
    assert list(X.columns) == FEATURES and not X.isna().any().any(), name

# Leakage evidence for posted_adjustment_amt: nonzero share by result, and on the unexamined 2024 returns.
leak = eligible.assign(posted_nonzero=eligible["posted_adjustment_amt"] != 0).groupby("exam_result")["posted_nonzero"].mean()
print("posted_adjustment_amt nonzero share by result:", leak.round(3).to_dict(),
      "| 2024 nonzero:", int((new_all["posted_adjustment_amt"] != 0).sum()))

# Missing withholding vs true zero stay different.
missing_check = pd.DataFrame({
    name: {"rows": len(d), "withholding empty": int(d["withholding_amt"].isna().sum()),
           "withholding true zero": int((d["withholding_amt"] == 0).sum()),
           "flag=1": int(X["withholding_missing"].sum()),
           "value 0 & flag=0": int(((X["withholding_amt"] == 0) & (X["withholding_missing"] == 0)).sum())}
    for name, d, X in [("train 2020-22", train_df, X_train), ("holdout 2023", holdout_df, X_holdout), ("new 2024", new_all, X_new)]
}).T
assert (missing_check["withholding empty"] == missing_check["flag=1"]).all()
assert (missing_check["withholding true zero"] == missing_check["value 0 & flag=0"]).all()
display(missing_check)
print("Shapes:", X_train.shape, X_holdout.shape, X_new.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# Your work here.

# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# Your work here.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# Your work here.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

# Your work here.