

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
