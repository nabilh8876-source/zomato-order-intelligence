"""Part E Task 6: fairness by city, human-oversight bands, a privacy classification and model-card metrics.

Run from the repo root: PYTHONPATH=. python scripts/partE_responsible_ai.py
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.utils import write_block

REPORT = "reports/partE_serving_and_responsible_ai.md"
SEED = 42
COST_MISSED, COST_MESSAGE = 120, 15
COST_HUMAN_CALL = 40          # assumption: a human support call costs about INR 40, versus INR 15 for a message

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
eta_pipe = joblib.load("models/eta_pipeline.joblib")
with open("models/cancel_threshold.json", encoding="utf-8") as f:
    threshold = json.load(f)["threshold"]

probability = cancel_pipe.predict_proba(test)[:, 1]
flagged = probability >= threshold
actual = test["cancelled"].to_numpy() == 1

# ---------- fairness by city at the chosen threshold ----------
rows = []
for city in sorted(test["city"].unique()):
    m = (test["city"] == city).to_numpy()
    tp, fp = int((flagged & actual & m).sum()), int((flagged & ~actual & m).sum())
    positives, negatives = int((actual & m).sum()), int((~actual & m).sum())
    rows.append({"city": city, "orders": int(m.sum()), "cancellations": positives, "flagged": tp + fp, "TP": tp, "FP": fp,
                 "selection_rate": round((tp + fp) / m.sum(), 4),
                 "true_positive_rate": round(tp / positives, 4) if positives else 0.0,
                 "false_positive_rate": round(fp / negatives, 4) if negatives else 0.0,
                 "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0})
fairness = pd.DataFrame(rows)
dpd = fairness["selection_rate"].max() - fairness["selection_rate"].min()
eod = fairness["true_positive_rate"].max() - fairness["true_positive_rate"].min()
ratio = fairness["selection_rate"].min() / fairness["selection_rate"].max()
print(fairness.to_string(index=False))
print(f"Demographic parity difference {dpd:.4f}; equal-opportunity difference {eod:.4f}; "
      f"selection ratio {ratio:.3f} ({'below 0.80: flagged' if ratio < 0.8 else 'at least 0.80'})")
write_block(REPORT, "task6_fairness", f"Threshold {threshold} on the test set.\n\n" + fairness.to_markdown(index=False)
            + f"\n\n- Demographic parity difference (max - min selection rate): {dpd:.4f}"
            + f"\n- Equal-opportunity difference (max - min true-positive rate): {eod:.4f}"
            + f"\n- Selection ratio (min / max selection rate): {ratio:.3f}"
            + (" - below 0.80, flagged" if ratio < 0.8 else " - at least 0.80"))

# ---------- human-oversight bands ----------
# Upper cut: rerun the cost sweep on training out-of-fold probabilities with the cost of a human call
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
oof = cross_val_predict(clone(cancel_pipe), train, train["cancelled"], cv=skf, method="predict_proba")[:, 1]
y = train["cancelled"].to_numpy() == 1
thresholds = np.round(np.arange(5, 96) / 100, 2)
costs = [(COST_MISSED * (~(oof >= t) & y).sum() + COST_HUMAN_CALL * ((oof >= t) & ~y).sum()) / len(y) * 1000
         for t in thresholds]
upper = float(thresholds[int(np.argmin(costs))])          # argmin takes the lowest threshold on a tie
bands = [("below " + str(threshold), probability < threshold, "no action", 0),
         (f"{threshold} to {upper}", (probability >= threshold) & (probability < upper), "proactive confirmation message", COST_MESSAGE),
         (f"{upper} and above", probability >= upper, "human support call", COST_HUMAN_CALL)]
band_rows = []
for name, m, action, unit_cost in bands:
    per_1000 = m.mean() * 1000
    band_rows.append({"risk_band": name, "action": action, "orders_per_1000": round(per_1000, 1),
                      "cancellations_per_1000": round((m & actual).mean() * 1000, 1),
                      "action_cost_inr_per_1000": round(per_1000 * unit_cost, 1)})
band_table = pd.DataFrame(band_rows)
print(f"Upper cut with a human call costing INR {COST_HUMAN_CALL}: {upper}")
print(band_table.to_string(index=False))
write_block(REPORT, "task6_oversight", f"- Lower cut: the cost-optimal threshold {threshold}. Upper cut: {upper}, from the same "
            f"sweep on training out-of-fold probabilities with an assumed INR {COST_HUMAN_CALL} per human call "
            f"(instead of INR {COST_MESSAGE} per message).\n\n" + band_table.to_markdown(index=False))

# ---------- privacy classification ----------
DIRECT, QUASI, NONE = "direct identifier", "quasi-identifier", "non-identifying"
privacy = [
    ("orders.csv", "order_id", DIRECT, "points to one order and, through it, one customer"),
    ("orders.csv", "customer_id", DIRECT, "points to one customer"),
    ("orders.csv", "restaurant_id", QUASI, "with time and city it narrows down who ordered"),
    ("orders.csv", "order_ts", QUASI, "exact times can single out a person when combined"),
    ("orders.csv", "city", QUASI, "location, identifying in combination"),
    ("orders.csv", "distance_km", QUASI, "hints at where the customer lives relative to the restaurant"),
    ("orders.csv", "items, order_value_inr, prep_time_min, rider_load, weather, payment_mode, promo_used, "
                   "delivery_time_min, cancelled, refund_issued", NONE, "order facts with no link to a person on their own"),
    ("restaurants.csv", "restaurant_id, cuisine, rating, avg_prep_min, price_tier", NONE, "about businesses, not people"),
    ("customers.csv", "customer_id", DIRECT, "points to one customer"),
    ("customers.csv", "city, monthly_orders, avg_order_value_inr, promo_share, late_night_share", QUASI,
     "a behaviour profile that can single out a person in combination"),
    ("interactions.csv", "user_id", DIRECT, "points to one user"),
    ("interactions.csv", "restaurant_id", QUASI, "the set of rated restaurants can re-identify a user"),
    ("interactions.csv", "rating", NONE, "a score on its own"),
    ("tickets.csv", "ticket_id", DIRECT, "points to one ticket and its sender"),
    ("tickets.csv", "text", QUASI, "free text can contain names, numbers or addresses"),
    ("tickets.csv", "category", NONE, "a label"),
    ("anomaly_truth.csv", "order_id", DIRECT, "points to one order"),
    ("help_center.json", "doc_id, text", NONE, "public policy text"),
    ("golden_set.json", "question, expected_doc_id", NONE, "test questions written for evaluation"),
]
privacy_table = pd.DataFrame(privacy, columns=["file", "columns", "class", "reason"])
write_block(REPORT, "task6_privacy", privacy_table.to_markdown(index=False))

# ---------- model-card metrics (overall and by city) ----------
eta_pred = eta_pipe.predict(test)
eta_city = test.assign(err=test["delivery_time_min"] - eta_pred).groupby("city")["err"].apply(
    lambda e: round(float(np.sqrt((e ** 2).mean())), 3)).rename("test_rmse").reset_index()
write_block("docs/model_card_eta.md", "metrics", "\n".join([
    f"- Model: {type(eta_pipe.named_steps['model']).__name__} pipeline in models/eta_pipeline.joblib",
    f"- Test RMSE {root_mean_squared_error(test['delivery_time_min'], eta_pred):.3f} min, "
    f"MAE {mean_absolute_error(test['delivery_time_min'], eta_pred):.3f} min ({len(test)} test orders)",
    "", eta_city.to_markdown(index=False)]))
cancel_city = fairness[["city", "orders", "cancellations", "true_positive_rate", "precision"]]
write_block("docs/model_card_cancel_risk.md", "metrics", "\n".join([
    f"- Model: {type(cancel_pipe.named_steps['model']).__name__} pipeline in models/cancel_pipeline.joblib, threshold {threshold}",
    f"- Test PR-AUC {average_precision_score(actual, probability):.4f}, ROC-AUC {roc_auc_score(actual, probability):.4f}, "
    f"positive rate {actual.mean():.4f}",
    "", cancel_city.to_markdown(index=False)]))
print("Wrote", REPORT, "and the metric blocks of docs/model_card_eta.md and docs/model_card_cancel_risk.md")
