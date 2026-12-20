# Model card: cancellation-risk model

## Intended use
Score each new order's chance of being cancelled so the team can send a confirmation message or a support call to the riskiest orders. Not for refusing orders or for judging customers.

## Training data
`data/train.csv` from Part A: 9,568 orders, 6.5 percent cancelled, split 80/20 stratified with seed 42. refund_issued and delivery_time_min are excluded because they exist only after the order.

## Metrics
Overall and per-segment test results are below (refreshed by `scripts/partE_responsible_ai.py`).

<!-- metrics:start -->
- Model: RandomForestClassifier pipeline in models/cancel_pipeline.joblib, threshold 0.55
- Test PR-AUC 0.2454, ROC-AUC 0.7641, positive rate 0.0656

| city      |   orders |   cancellations |   true_positive_rate |   precision |
|:----------|---------:|----------------:|---------------------:|------------:|
| Bengaluru |      518 |              33 |               0.303  |      0.1266 |
| Delhi     |      450 |              25 |               0.56   |      0.2121 |
| Hyderabad |      426 |              29 |               0.5862 |      0.2464 |
| Mumbai    |      525 |              29 |               0.6207 |      0.1748 |
| Pune      |      473 |              41 |               0.439  |      0.2368 |
<!-- metrics:end -->

## Limitations
- Precision is about 0.2 at the chosen threshold: most flagged orders are not cancelled.
- The INR 120 and INR 15 costs are assumptions; a different cost changes the threshold.
- Synthetic data; the PyTorch challenger did not beat the forest.

## Ethical considerations
- Selection rates differ by city (selection ratio 0.748, below 0.80), so some cities get more checks; this is flagged in the Part E report.
- Payment mode (cash on delivery) is a strong feature and may stand in for income; the action on a flag is a reminder or call, never a refusal.
- A human handles the highest-risk band (see the oversight table).
