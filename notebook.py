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

# DBTITLE 1,Outcome 3: train and record two candidates
# Outcome 3: train and record two candidates (rules 5 and 6)
import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from mlflow.models import infer_signature

mlflow.set_experiment(EXPERIMENT)

# ── Candidate 1: Logistic Regression (with scaling) ─────────────────────────
pipe_lr = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
pipe_lr.fit(X_train, y_train)

y_pred_lr = pipe_lr.predict(X_holdout)
y_prob_lr = pipe_lr.predict_proba(X_holdout)[:, 1]

lr_metrics = {
    "accuracy": accuracy_score(y_holdout, y_pred_lr),
    "f1": f1_score(y_holdout, y_pred_lr, zero_division=0),
    "roc_auc": roc_auc_score(y_holdout, y_prob_lr),
}
print("Logistic Regression holdout metrics:", {k: round(v, 4) for k, v in lr_metrics.items()})
assert lr_metrics["accuracy"] > BASELINE_ACCURACY, "Candidate 1 does not beat baseline"

sig_lr = infer_signature(X_train.head(100), pipe_lr.predict(X_train.head(100)))
with mlflow.start_run(run_name="logistic_regression") as run_lr:
    mlflow.log_params({"model_type": "LogisticRegression", "scaler": "StandardScaler", "max_iter": 1000})
    mlflow.log_metrics(lr_metrics)
    mlflow.sklearn.log_model(pipe_lr, "model", signature=sig_lr, input_example=X_train.head(3))

run_id_lr = run_lr.info.run_id
print(f"Candidate 1 run_id: {run_id_lr}")

# ── Candidate 2: Decision Tree ───────────────────────────────────────────────
tree_clf = DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=42)
tree_clf.fit(X_train, y_train)

y_pred_tree = tree_clf.predict(X_holdout)
y_prob_tree = tree_clf.predict_proba(X_holdout)[:, 1]

tree_metrics = {
    "accuracy": accuracy_score(y_holdout, y_pred_tree),
    "f1": f1_score(y_holdout, y_pred_tree, zero_division=0),
    "roc_auc": roc_auc_score(y_holdout, y_prob_tree),
}
print("Decision Tree holdout metrics:", {k: round(v, 4) for k, v in tree_metrics.items()})
assert tree_metrics["accuracy"] > BASELINE_ACCURACY, "Candidate 2 does not beat baseline"

sig_tree = infer_signature(X_train.head(100), tree_clf.predict(X_train.head(100)))
with mlflow.start_run(run_name="decision_tree") as run_tree:
    mlflow.log_params({"model_type": "DecisionTreeClassifier", "max_depth": 6, "min_samples_leaf": 20})
    mlflow.log_metrics(tree_metrics)
    mlflow.sklearn.log_model(tree_clf, "model", signature=sig_tree, input_example=X_train.head(3))

run_id_tree = run_tree.info.run_id
print(f"Candidate 2 run_id: {run_id_tree}")

# runs.csv is exported in section 4, after each run's final-flag metrics are logged.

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

# DBTITLE 1,Outcome 3: compare the candidates from the runs
# Outcome 3: compare the two candidates from what their MLflow runs recorded, beside the baseline.
run_comparison = []
for rid in (run_id_lr, run_id_tree):
    r = mlflow.get_run(rid)
    assert r.info.status == "FINISHED"
    run_comparison.append({
        "run_name": r.data.tags.get("mlflow.runName"), "run_id": rid,
        "model_type": r.data.params.get("model_type"),
        "accuracy": r.data.metrics["accuracy"], "baseline_accuracy": BASELINE_ACCURACY,
        "beats_baseline": r.data.metrics["accuracy"] > BASELINE_ACCURACY,
        "roc_auc": r.data.metrics["roc_auc"], "f1": r.data.metrics["f1"],
    })
run_comparison = pd.DataFrame(run_comparison)
assert run_comparison["model_type"].nunique() == 2 and run_comparison["run_name"].is_unique
display(run_comparison)
print("Read back from MLflow. Accuracy and F1 are at the 0.5 score; the capacity-list counts are compared in section 4.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# DBTITLE 1,Outcome 4: confusion counts, threshold, candidate and 2024 list
# Outcome 4: set the group's list (rule 7: 4 returns for every 100 scored)
import math
import time
from mlflow.tracking import MlflowClient
from mlflow.entities import Metric, Param

CAPACITY_PER_100 = 4
TIE_RULE = "score descending, then return_id ascending"


def capacity_select(return_ids, scores, k=None):
    """Order by score (desc), break ties by return_id (asc), flag the first k (k = capacity)."""
    d = pd.DataFrame({"return_id": np.asarray(return_ids), "change_score": np.asarray(scores, dtype=float)})
    d = d.sort_values(["change_score", "return_id"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    capacity = math.floor(len(d) * CAPACITY_PER_100 / 100)
    k = capacity if k is None else k
    assert 0 < k <= capacity, "the list never holds more returns than the capacity"
    cutoff = float(d["change_score"].iloc[capacity - 1])  # capacity threshold, always calculated
    d["selected"] = (d.index < k).astype(int)
    check = {"batch_size": len(d), "capacity": capacity, "capacity_cutoff": cutoff,
             "above_cutoff": int((d["change_score"] > cutoff).sum()),
             "equal_cutoff": int((d["change_score"] == cutoff).sum()),
             "flagged": int(d["selected"].sum())}
    return d, check


def confusion(selected, actual):
    s, a = np.asarray(selected), np.asarray(actual)
    tp, fp = int(((s == 1) & (a == 1)).sum()), int(((s == 1) & (a == 0)).sum())
    fn, tn = int(((s == 0) & (a == 1)).sum()), int(((s == 0) & (a == 0)).sum())
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0}


candidates = {
    "logistic_regression": {"run_id": run_id_lr, "model": pipe_lr, "holdout_scores": y_prob_lr},
    "decision_tree": {"run_id": run_id_tree, "model": tree_clf, "holdout_scores": y_prob_tree},
}
y_by_id = dict(zip(holdout_df["return_id"], y_holdout))

# 1. Each candidate on the eligible 2023 returns, at full capacity and at stricter cutoffs.
rows, checks, strict_rows, holdout_exports = [], [], [], []
for name, c in candidates.items():
    ranked, chk = capacity_select(holdout_df["return_id"], c["holdout_scores"])
    ranked["actual_change"] = ranked["return_id"].map(y_by_id).astype(int)
    m = confusion(ranked["selected"], ranked["actual_change"])
    c.update(ranked_holdout=ranked, holdout_metrics=m)
    rows.append({"candidate": name, **m})
    checks.append({"batch": f"2023 holdout: {name}", **chk})
    holdout_exports.append(ranked.assign(run_id=c["run_id"]))
    for k in (10, 20, 30, chk["capacity"]):
        r, _ = capacity_select(holdout_df["return_id"], c["holdout_scores"], k)
        strict_rows.append({"candidate": name, "flagged": k,
                            **confusion(r["selected"], r["return_id"].map(y_by_id))})

holdout_results = pd.DataFrame(rows)
print("Eligible 2023 returns at capacity (positive = closed with change):")
display(holdout_results)
print("How a stricter (shorter) list changes the errors on 2023:")
display(pd.DataFrame(strict_rows))

# 2. Which error costs more for Harbor, and the threshold it sets.
COST_SENTENCE = (
    "For Harbor a missed change (false negative) costs more: the group already staffs examiners for "
    "4 returns in 100, so a slot left empty saves no examiner hours, while every changed return nobody "
    "opens leaves the tax as filed and is counted as missed in the director's yearly report. "
    "So the list uses the full capacity, and among candidates we pick the one that finds the most changes in it, "
    "which at a fixed list length also means the fewest no-change examinations."
)
print(COST_SENTENCE)

# 3. Choose the candidate: most true positives at capacity; on a tie, the one whose capacity cut
#    falls on fewer tied scores, so fewer of its picks depend on the arbitrary tie rule.
ties_at_cut = {c["batch"].split(": ")[1]: c["equal_cutoff"] for c in checks}
chosen_name = max(candidates, key=lambda n: (candidates[n]["holdout_metrics"]["tp"], -ties_at_cut[n]))
chosen = candidates[chosen_name]
print(f"Chosen candidate: {chosen_name} (run {chosen['run_id']}); ties at 2023 cut: {ties_at_cut}")

# 4. Score 2024 with the chosen candidate (trained on 2020-2022 only) and give the group its list.
new_scores = chosen["model"].predict_proba(X_new)[:, 1]
new_list, new_chk = capacity_select(new_all["return_id"], new_scores)
checks.append({"batch": f"2024 new: {chosen_name}", **new_chk})
check_table = pd.DataFrame(checks)
display(check_table)
print(f"Tie rule: {TIE_RULE}. Returns tied at the cut beyond capacity are not listed; the group's "
      "examination lead chooses between tied returns, and this notebook records return_id order as that choice.")
display(new_list[new_list["selected"] == 1])

# 5. Record the final-flag metrics on each run, then re-export the runs.
client = MlflowClient()
for name, c in candidates.items():
    m = c["holdout_metrics"]
    client.log_batch(c["run_id"],
                     metrics=[Metric(k, float(v), int(time.time() * 1000), 1) for k, v in m.items()],
                     params=[Param("train_years", "2020-2022"), Param("holdout_year", "2023"),
                             Param("measure", f"top {CAPACITY_PER_100} per 100 by change_score; tie {TIE_RULE}")])
export_candidate_runs(run_id_lr, run_id_tree)

# 6. Prediction exports, written from the arrays used above, at full precision.
OUTPUTS.mkdir(exist_ok=True)
holdout_pred = pd.concat(holdout_exports)[["run_id", "return_id", "change_score", "selected", "actual_change"]]
holdout_pred.to_csv(OUTPUTS / "holdout_predictions.csv", index=False, float_format="%.17g")
new_list[["return_id", "change_score", "selected"]].to_csv(OUTPUTS / "new_returns_list.csv", index=False, float_format="%.17g")

# Checks: exports agree with the counts and metrics.
back = pd.read_csv(OUTPUTS / "holdout_predictions.csv")
runs_back = pd.read_csv(OUTPUTS / "runs.csv").set_index("run_id")
for name, c in candidates.items():
    b = back[back["run_id"] == c["run_id"]]
    assert len(b) == len(holdout_df) and b["selected"].sum() == 40
    assert confusion(b["selected"], b["actual_change"]) == c["holdout_metrics"]
    for k, v in c["holdout_metrics"].items():
        assert math.isclose(runs_back.loc[c["run_id"], f"metrics.{k}"], v), (name, k)
nl = pd.read_csv(OUTPUTS / "new_returns_list.csv")
assert len(nl) == 500 and nl["selected"].sum() == new_chk["capacity"] == 20
print("Exports written and checked:", sorted(p.name for p in OUTPUTS.iterdir()))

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

# DBTITLE 1,Outcome 5: top return explanation and groups A and B
# Outcome 5: make the list defensible (rules 3 and 8)
# 5a. What moved the score of the return at the top of the 2024 list.
X_2024 = X_new.set_index(new_all["return_id"])
top_return_id = new_list.loc[new_list["selected"] == 1, "return_id"].iloc[0]
top_pushes = pushes(chosen["model"], X_train, X_2024.loc[[top_return_id], X_train.columns])
print(f"Top return: {top_return_id}, change_score {new_list.loc[new_list['return_id'] == top_return_id, 'change_score'].iloc[0]:.4f}")
display(top_pushes)
print("Training medians for reference:", X_train.median().round(0).to_dict())

# 5b. How much of group A's and B's eligible 2023 returns the chosen candidate's final flags take.
#     synthetic_group is joined only here, after scoring; it is never a feature.
assert "synthetic_group" not in FEATURES
flags_2023 = chosen["ranked_holdout"].merge(holdout_df[["return_id", "synthetic_group"]], on="return_id", validate="1:1")
assert len(flags_2023) == len(holdout_df) and flags_2023["selected"].sum() == 40
group_rates = (flags_2023.groupby("synthetic_group")
               .agg(eligible=("selected", "size"), selected=("selected", "sum"),
                    actual_changes=("actual_change", "sum"))
               .assign(selection_rate=lambda d: d["selected"] / d["eligible"],
                       change_rate=lambda d: d["actual_changes"] / d["eligible"]))
group_rates["selected_and_changed"] = (flags_2023[flags_2023["selected"] == 1]
                                       .groupby("synthetic_group")["actual_change"].sum())
assert group_rates["selected"].sum() == 40 and group_rates["eligible"].sum() == len(holdout_df)
gap_pp = 100 * (group_rates["selection_rate"].max() - group_rates["selection_rate"].min())
display(group_rates.reset_index())
print(f"Selection-rate gap: {gap_pp:.2f} percentage points (higher rate minus lower). "
      "The comparison alone cannot say what caused the difference.")
group_rates.reset_index().to_csv(OUTPUTS / "group_rates_2023.csv", index=False)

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

# DBTITLE 1,Outcome 6: final checks and reproducibility record
# Outcome 6: the technique choices are written in SUBMISSION.md. This cell checks the exports
# from this execution and prints the facts needed under "Files and limits".
import platform
import sklearn

runs_csv = pd.read_csv(OUTPUTS / "runs.csv")
hold_csv = pd.read_csv(OUTPUTS / "holdout_predictions.csv")
new_csv = pd.read_csv(OUTPUTS / "new_returns_list.csv")

# runs.csv: exactly this execution's two runs, the required metrics, no user name or path.
assert set(runs_csv["run_id"]) == {run_id_lr, run_id_tree} and runs_csv["run_name"].is_unique
for m in ("tn", "fp", "fn", "tp", "precision", "recall"):
    assert f"metrics.{m}" in runs_csv.columns, m
assert not runs_csv.astype(str).apply(lambda col: col.str.contains(workspace_user, regex=False)).any().any()

# holdout_predictions.csv: one row per eligible 2023 return per candidate, joined by run ID.
assert list(hold_csv.columns) == ["run_id", "return_id", "change_score", "selected", "actual_change"]
assert hold_csv.groupby("run_id").size().to_dict() == {run_id_lr: 1000, run_id_tree: 1000}
assert set(hold_csv["selected"]) <= {0, 1} and set(hold_csv["actual_change"]) <= {0, 1}

# new_returns_list.csv: 500 returns in score order with the tie rule; the chosen run's scores.
assert list(new_csv.columns) == ["return_id", "change_score", "selected"] and len(new_csv) == 500
expected_order = new_csv.sort_values(["change_score", "return_id"], ascending=[False, True], kind="mergesort")
assert new_csv["return_id"].tolist() == expected_order["return_id"].tolist()
assert np.allclose(new_csv.set_index("return_id").loc[new_all["return_id"], "change_score"].to_numpy(),
                   chosen["model"].predict_proba(X_new)[:, 1], rtol=0, atol=1e-15)
assert new_csv["selected"].sum() == 20 and new_csv["selected"].head(20).eq(1).all()
assert new_csv.loc[0, "return_id"] == top_return_id

display(baseline_check)
display(check_table)
reproduce = {
    "closed_returns version": CLOSED_VERSION, "new_returns version": NEW_VERSION,
    "python": platform.python_version(), "scikit-learn": sklearn.__version__,
    "mlflow": mlflow.__version__, "shap": shap.__version__, "pandas": pd.__version__, "numpy": np.__version__,
    "seeds": "random_state=42 (both models)", "row order": "return_id ascending", "tie rule": TIE_RULE,
    "candidate runs": {"logistic_regression": run_id_lr, "decision_tree": run_id_tree},
    "chosen run": chosen["run_id"], "chosen candidate": chosen_name,
}
for k, v in reproduce.items():
    print(f"{k}: {v}")
print("All export checks passed:", sorted(p.name for p in OUTPUTS.iterdir()))