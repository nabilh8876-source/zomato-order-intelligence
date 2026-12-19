"""Part E Task 3: release gates. Exits with code 1 if any gate fails.

Run from the repo root: PYTHONPATH=. python mlops/pipeline_gates.py data/train.csv
Optional: --min-minority 0.05 (the minimum share of the rarer class; configurable because a naturally
rare event would fail a fixed bar for the wrong reason).
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.features import INPUT_COLUMNS
from src.utils import write_block

parser = argparse.ArgumentParser(description="Data, model and output gates before a release")
parser.add_argument("data_path", help="training data to check, for example data/train.csv")
parser.add_argument("--min-minority", type=float, default=0.05, help="minimum share of the rarer cancelled class")
args = parser.parse_args()

eta_pipe = joblib.load("models/eta_pipeline.joblib")
cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
with open("models/cancel_threshold.json", encoding="utf-8") as f:
    threshold = json.load(f)["threshold"]
data = pd.read_csv(args.data_path)
test = pd.read_csv("data/test.csv")
train = pd.read_csv("data/train.csv")


def gate(name, checks):
    """checks: list of (passed, reason). The gate passes only if every check passes."""
    failed = [reason for passed, reason in checks if not passed]
    status = "PASS" if not failed else "FAIL"
    detail = "; ".join(failed) if failed else "; ".join(reason for _, reason in checks)
    return {"gate": name, "status": status, "detail": detail}


# Data gate
X = cancel_pipe[:-1].transform(data)
expected_features = cancel_pipe.named_steps["model"].n_features_in_
constant = [c for c in INPUT_COLUMNS if data[c].nunique(dropna=True) <= 1]
labels = sorted(int(v) for v in data["cancelled"].dropna().unique())
minority = min((data["cancelled"] == 1).mean(), (data["cancelled"] == 0).mean())
data_gate = gate("data", [
    (not np.isnan(X).any(), "no missing values after the pipeline's imputation"),
    (X.shape[1] == expected_features, f"{X.shape[1]} features (expected {expected_features})"),
    (set(labels) <= {0, 1}, f"cancelled is binary {labels}"),
    (not constant, "no constant feature" if not constant else f"constant feature(s): {constant}"),
    (minority >= args.min_minority, f"minority share {minority:.3f} (minimum {args.min_minority})"),
])

# Model gate (scored on the test set)
eta_pred = eta_pipe.predict(test)
eta_rmse = root_mean_squared_error(test["delivery_time_min"], eta_pred)
baseline_rmse = root_mean_squared_error(test["delivery_time_min"], np.full(len(test), train["delivery_time_min"].mean()))
probability = cancel_pipe.predict_proba(test)[:, 1]
pr_auc = average_precision_score(test["cancelled"], probability)
positive_rate = test["cancelled"].mean()
model_gate = gate("model", [
    (eta_rmse <= 0.7 * baseline_rmse, f"ETA test RMSE {eta_rmse:.3f} vs baseline {baseline_rmse:.3f} "
                                      f"({1 - eta_rmse / baseline_rmse:.1%} lower; at least 30% required)"),
    (pr_auc >= 2 * positive_rate, f"cancel-risk PR-AUC {pr_auc:.3f} vs 2 x positive rate {2 * positive_rate:.3f}"),
    (not np.isnan(probability).any(), "no NaN probabilities"),
])

# Output gate
labels_out = sorted(int(v) for v in set((probability >= threshold).astype(int)))
output_gate = gate("output", [
    (set(labels_out) <= {0, 1}, f"cancel labels are only {labels_out}"),
    ((eta_pred > 0).all(), f"every ETA is positive (smallest {eta_pred.min():.2f} min)"),
])

results = pd.DataFrame([data_gate, model_gate, output_gate])
exit_code = 0 if (results["status"] == "PASS").all() else 1
print(results.to_string(index=False))
print("Exit code:", exit_code)
block = "gates_pass" if exit_code == 0 else "gates_fail"
write_block("docs/verification_log.md", block,
            f"## Release gates on `{args.data_path}` ({'passing' if exit_code == 0 else 'failing'} run)\n\n"
            + results.to_markdown(index=False) + f"\n\nExit code: {exit_code}")
sys.exit(exit_code)
