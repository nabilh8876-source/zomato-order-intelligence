"""Part B Stage 2: cancellation-risk classifier.

Run from the repo root after both Part A scripts:
PYTHONPATH=. python scripts/partB_cancel.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features
from src.utils import write_block

REPORT = "reports/partB_cancel_risk.md"
MODEL_PATH = "models/cancel_pipeline.joblib"
THRESHOLD_PATH = "models/cancel_threshold.json"
TARGET = "cancelled"
SEED = 42
COST_MISSED = 120   # INR lost when a cancellation is not flagged (false negative)
COST_FLAG = 15      # INR spent on a needless flag (false positive)

os.makedirs("models", exist_ok=True)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y = train[TARGET]
y_test = test[TARGET]
freq_counts = train["restaurant_id"].value_counts()
negatives, positives = int((y == 0).sum()), int((y == 1).sum())


def make_prep(numeric, categorical, linear):
    """Fill blanks, scale numbers (trees too, so Stage 3 can reuse it), one-hot the categories."""
    numbers = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    onehot = OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False)
    categories = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", onehot)])
    return ColumnTransformer([("num", numbers, numeric), ("cat", categories, categorical)])


def features_step(function=build_features):
    return FunctionTransformer(function, kw_args={"freq_counts": freq_counts})


def make_pipe(model, linear, numeric=NUMERIC_FEATURES, categorical=CATEGORICAL_FEATURES, function=build_features):
    return Pipeline([("features", features_step(function)),
                     ("prep", make_prep(numeric, categorical, linear)),
                     ("model", model)])


def metrics_at(y_true, probability, threshold):
    """Confusion-matrix cells, precision, recall, F1 and cost per 1,000 orders at one threshold."""
    predicted = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    cost = (COST_MISSED * fn + COST_FLAG * fp) / len(y_true) * 1000
    return {"threshold": threshold, "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
            "cost_per_1000": round(cost, 2)}


# ---------- Task 9: framing and imbalance ----------
counts = pd.DataFrame({"set": ["train", "test"],
                       "not_cancelled": [negatives, int((y_test == 0).sum())],
                       "cancelled": [positives, int((y_test == 1).sum())]})
counts["positive_rate"] = (counts["cancelled"] / (counts["cancelled"] + counts["not_cancelled"])).round(4)
dummy = DummyClassifier(strategy="most_frequent").fit(train, y)
dummy_accuracy = (dummy.predict(test) == y_test).mean()
print(counts.to_string(index=False))
print(f"Task 9 - 'never cancelled' accuracy on test {dummy_accuracy:.4f}; no-skill PR-AUC = positive rate {y_test.mean():.4f}")
write_block(REPORT, "task9_counts", counts.to_markdown(index=False) + "\n\n"
            + f"- A 'never cancelled' DummyClassifier scores {dummy_accuracy:.4f} accuracy on test.\n"
            + f"- A no-skill model's PR-AUC equals the positive rate, {y_test.mean():.4f}.")

# ---------- Task 10: leakage audit with evidence ----------
LEAKY = ["refund_issued", "delivery_time_min"]


def features_with_leaks(df, freq_counts):
    """The normal features plus two columns that only exist after the order: used for the audit only."""
    out = build_features(df, freq_counts)
    for column in LEAKY:
        out[column] = df[column].to_numpy()
    return out


leaky_pipe = make_pipe(LogisticRegression(max_iter=2000), linear=True,
                       numeric=NUMERIC_FEATURES + LEAKY, function=features_with_leaks).fit(train, y)
leaky_auc = roc_auc_score(y_test, leaky_pipe.predict_proba(test)[:, 1])
print(f"Task 10 - logistic regression WITH refund_issued and delivery_time_min: test ROC-AUC {leaky_auc:.4f}")
leakage = pd.DataFrame([
    ("refund_issued", "excluded", "set after the order; it is 1 for every cancelled order, so it reveals the answer"),
    ("delivery_time_min", "excluded", "known only after delivery, and a cancelled order is never delivered"),
    ("order_id, customer_id", "excluded", "identifiers with no information about the order"),
    ("is_value_outlier", "excluded", "an audit flag from Part A, not a property of the order"),
    ("prep_time_min", "excluded", "actual kitchen time is known only after cooking"),
    ("rider_load", "excluded", "no rider is assigned when the risk is scored"),
], columns=["column", "decision", "reason"])
write_block(REPORT, "task10_leakage", f"- Test ROC-AUC with the two leaky columns added: {leaky_auc:.4f}\n\n"
            + leakage.to_markdown(index=False))

# ---------- Task 11: logistic regression at the 0.5 threshold ----------
logit_rows = []
for name, model in [("default", LogisticRegression(max_iter=2000)),
                    ("class_weight=balanced", LogisticRegression(max_iter=2000, class_weight="balanced"))]:
    pipe = make_pipe(model, linear=True).fit(train, y)
    probability = pipe.predict_proba(test)[:, 1]
    row = metrics_at(y_test, probability, 0.5)
    predicted = (probability >= 0.5).astype(int)
    # Our formulas from the matrix cells must match scikit-learn's own functions
    assert abs(row["precision"] - precision_score(y_test, predicted, zero_division=0)) < 1e-4
    assert abs(row["recall"] - recall_score(y_test, predicted, zero_division=0)) < 1e-4
    assert abs(row["f1"] - f1_score(y_test, predicted, zero_division=0)) < 1e-4
    logit_rows.append({"model": name, **row})
    if name == "default":
        five = pd.DataFrame({"order_id": test["order_id"].head(5), "probability": probability[:5].round(4),
                             "prediction_at_0.5": predicted[:5], "actual": y_test.head(5).to_numpy()})
logit_table = pd.DataFrame(logit_rows).drop(columns=["threshold", "cost_per_1000"])
print(logit_table.to_string(index=False))
print(five.to_string(index=False))
write_block(REPORT, "task11_logistic", logit_table.to_markdown(index=False)
            + "\n\nPrecision, recall and F1 were recomputed from the matrix cells and match scikit-learn.\n\n"
            + five.to_markdown(index=False))

# ---------- Task 12: five approaches on the same stratified folds ----------
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
spw = negatives / positives
approaches = {
    "logistic_default": make_pipe(LogisticRegression(max_iter=2000), linear=True),
    "logistic_balanced": make_pipe(LogisticRegression(max_iter=2000, class_weight="balanced"), linear=True),
    "logistic_smote": ImbPipeline([("features", features_step()),
                                   ("prep", make_prep(NUMERIC_FEATURES, CATEGORICAL_FEATURES, linear=True)),
                                   ("smote", SMOTE(random_state=SEED)),
                                   ("model", LogisticRegression(max_iter=2000))]),
    "random_forest_balanced": make_pipe(RandomForestClassifier(n_estimators=200, min_samples_leaf=10,
                                                               class_weight="balanced", random_state=SEED,
                                                               n_jobs=-1), linear=False),
    "xgboost_weighted": make_pipe(XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                                                colsample_bytree=0.8, scale_pos_weight=spw, random_state=SEED),
                                  linear=False),
}
cv_rows = []
for name, pipe in approaches.items():
    scores = cross_validate(pipe, train, y, cv=skf,
                            scoring=["precision", "recall", "f1", "average_precision", "roc_auc"])
    cv_rows.append({"approach": name,
                    "precision": round(scores["test_precision"].mean(), 4),
                    "recall": round(scores["test_recall"].mean(), 4),
                    "f1": round(scores["test_f1"].mean(), 4),
                    "pr_auc": round(scores["test_average_precision"].mean(), 4),
                    "roc_auc": round(scores["test_roc_auc"].mean(), 4),
                    "pr_auc_fold_sd": round(scores["test_average_precision"].std(), 4)})
cv_table = pd.DataFrame(cv_rows)
chosen_name = cv_table.loc[cv_table["pr_auc"].idxmax(), "approach"]
print(cv_table.to_string(index=False))
print("Task 12 - chosen by highest mean PR-AUC:", chosen_name)
write_block(REPORT, "task12_approaches", cv_table.to_markdown(index=False)
            + f"\n\nChosen by the rule (highest mean PR-AUC): **{chosen_name}**")

# ---------- Task 13: decision tree and pruning ----------
tree_rows = []
for name, tree in [("unlimited", DecisionTreeClassifier(criterion="gini", random_state=SEED)),
                   ("pruned", DecisionTreeClassifier(criterion="gini", max_depth=5, min_samples_leaf=50,
                                                     random_state=SEED))]:
    pipe = make_pipe(tree, linear=False).fit(train, y)
    tree_rows.append({"tree": name,
                      "train_pr_auc": round(average_precision_score(y, pipe.predict_proba(train)[:, 1]), 4),
                      "test_pr_auc": round(average_precision_score(y_test, pipe.predict_proba(test)[:, 1]), 4)})
    if name == "pruned":
        pruned_pipe = pipe
tree_table = pd.DataFrame(tree_rows)
tree_table["gap"] = (tree_table["train_pr_auc"] - tree_table["test_pr_auc"]).round(4)
print(tree_table.to_string(index=False))

p1 = y.mean()
root_gini = 1 - ((1 - p1) ** 2 + p1 ** 2)
library_gini = pruned_pipe.named_steps["model"].tree_.impurity[0]
assert abs(root_gini - library_gini) < 1e-9, "root Gini does not match the tree"
names = list(pruned_pipe.named_steps["prep"].get_feature_names_out())
tree_text = export_text(pruned_pipe.named_steps["model"], feature_names=names, max_depth=4)
print(f"Task 13 - root Gini by hand {root_gini:.6f} = tree {library_gini:.6f}")
write_block(REPORT, "task13_trees", tree_table.to_markdown(index=False)
            + f"\n\n- Root Gini by hand 1 - (p0^2 + p1^2) = {root_gini:.6f}; the tree's root impurity = {library_gini:.6f}\n\n"
            + "```\n" + tree_text + "```")

# ---------- Task 14: threshold by business cost ----------
chosen_pipe = approaches[chosen_name]
oof = cross_val_predict(chosen_pipe, train, y, cv=skf, method="predict_proba")[:, 1]
thresholds = np.round(np.arange(5, 96) / 100, 2)
sweep = pd.DataFrame([metrics_at(y, oof, t) for t in thresholds])
best_cost = sweep["cost_per_1000"].min()
best_threshold = float(sweep.loc[sweep["cost_per_1000"] == best_cost, "threshold"].min())  # tie rule: lowest
print(f"Task 14 - cheapest threshold on training out-of-fold probabilities: {best_threshold} "
      f"(cost {best_cost} INR per 1,000 orders)")

final_pipe = chosen_pipe.fit(train, y)
test_probability = final_pipe.predict_proba(test)[:, 1]
test_rows = pd.DataFrame([metrics_at(y_test, test_probability, best_threshold),
                          metrics_at(y_test, test_probability, 0.5)])
flag_nobody = metrics_at(y_test, np.zeros(len(y_test)), 0.5)["cost_per_1000"]
flag_everyone = metrics_at(y_test, np.ones(len(y_test)), 0.5)["cost_per_1000"]
print(test_rows.to_string(index=False))
print(f"         for comparison: flag nobody {flag_nobody} INR, flag everyone {flag_everyone} INR per 1,000 orders")
with open(THRESHOLD_PATH, "w", encoding="utf-8", newline="\n") as f:
    json.dump({"threshold": best_threshold, "chosen_on": "training out-of-fold probabilities",
               "model": chosen_name, "cost_missed_inr": COST_MISSED, "cost_flag_inr": COST_FLAG}, f, indent=2)
write_block(REPORT, "task14_threshold", "\n".join([
    f"- Model: {chosen_name}. Thresholds 0.05 to 0.95 tried on training out-of-fold probabilities.",
    f"- Cheapest threshold: {best_threshold} ({best_cost} INR per 1,000 orders). Tie rule: the lowest threshold wins.",
    f"- For comparison on test: flagging nobody costs {flag_nobody} INR and flagging everyone {flag_everyone} INR per 1,000 orders.",
    "- Test set at the chosen threshold and at 0.5:",
    "",
    test_rows.to_markdown(index=False),
]))

# ---------- Task 15: SHAP explanation with XGBoost ----------
xgb_pipe = approaches["xgboost_weighted"]
if chosen_name != "xgboost_weighted":
    xgb_pipe = xgb_pipe.fit(train, y)
xgb_model = xgb_pipe.named_steps["model"]
X_test = xgb_pipe[:-1].transform(test)
xgb_names = list(xgb_pipe.named_steps["prep"].get_feature_names_out())
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test)
base_value = float(np.ravel(explainer.expected_value)[0])
margin = xgb_model.predict(X_test, output_margin=True)
assert np.allclose(base_value + shap_values.sum(axis=1), margin, atol=1e-4), "SHAP values do not add up"

global_top5 = (pd.Series(np.abs(shap_values).mean(axis=0), index=xgb_names)
               .sort_values(ascending=False).head(5).round(4).reset_index())
global_top5.columns = ["feature", "mean_abs_shap"]
risk = xgb_model.predict_proba(X_test)[:, 1]
picks = {"highest risk": int(np.argmax(risk)),
         "nearest the median": int(np.argmin(np.abs(risk - np.median(risk)))),
         "lowest risk": int(np.argmin(risk))}
order_rows = []
for label, i in picks.items():
    top3 = pd.Series(shap_values[i], index=xgb_names).sort_values(key=np.abs, ascending=False).head(3)
    order_rows.append({"order": label, "order_id": int(test["order_id"].iloc[i]),
                       "risk": round(float(risk[i]), 4), "base_value_log_odds": round(base_value, 4),
                       "top_3_contributions": ", ".join(f"{name} {value:+.3f}" for name, value in top3.items())})
order_table = pd.DataFrame(order_rows)
print(global_top5.to_string(index=False))
print(order_table.to_string(index=False))
write_block(REPORT, "task15_shap", "Global importance (mean |SHAP|, log-odds):\n\n" + global_top5.to_markdown(index=False)
            + "\n\nThree test orders (contributions are in log-odds; the sum check passed within 1e-4):\n\n"
            + order_table.to_markdown(index=False))

# ---------- Task 16: save the pipeline ----------
joblib.dump(final_pipe, MODEL_PATH, compress=3)
size_mb = os.path.getsize(MODEL_PATH) / 1024 / 1024
assert size_mb < 25, "the model file is too large for the repo"
reloaded = joblib.load(MODEL_PATH)
assert np.allclose(reloaded.predict_proba(test.head(5))[:, 1], test_probability[:5]), "reloaded model differs"
print(f"Task 16 - saved {MODEL_PATH} ({size_mb:.2f} MB) and {THRESHOLD_PATH}")
write_block(REPORT, "task16_artefact", f"- `{MODEL_PATH}`: {size_mb:.2f} MB, model {chosen_name}, threshold {best_threshold} "
            f"in `{THRESHOLD_PATH}`")
print("Wrote", REPORT)