

<!-- task9_counts:start -->
| set   |   not_cancelled |   cancelled |   positive_rate |
|:------|----------------:|------------:|----------------:|
| train |            8942 |         626 |          0.0654 |
| test  |            2235 |         157 |          0.0656 |

- A 'never cancelled' DummyClassifier scores 0.9344 accuracy on test.
- A no-skill model's PR-AUC equals the positive rate, 0.0656.
<!-- task9_counts:end -->

## Why accuracy is misleading here
Only 6.56 percent of test orders are cancelled, so a model that always predicts "not cancelled" still scores 93.44 percent accuracy while catching no cancellations. Default logistic regression falls into the same trap: precision 0.70 because it barely flags anything, but recall 0.0446, so it misses over 95 percent of real cancellations. We therefore judge models by PR-AUC, where a no-skill model scores only 0.0656, because it measures how well the rare cancellations are found without flooding the team with false alarms.



<!-- task10_leakage:start -->
- Test ROC-AUC with the two leaky columns added: 0.9976

| column                | decision   | reason                                                                           |
|:----------------------|:-----------|:---------------------------------------------------------------------------------|
| refund_issued         | excluded   | set after the order; it is 1 for every cancelled order, so it reveals the answer |
| delivery_time_min     | excluded   | known only after delivery, and a cancelled order is never delivered              |
| order_id, customer_id | excluded   | identifiers with no information about the order                                  |
| is_value_outlier      | excluded   | an audit flag from Part A, not a property of the order                           |
| prep_time_min         | excluded   | actual kitchen time is known only after cooking                                  |
| rider_load            | excluded   | no rider is assigned when the risk is scored                                     |
<!-- task10_leakage:end -->

## Why the leaky columns give ROC-AUC 0.998
With the two leaky columns the test ROC-AUC jumps to 0.9976 because they give the answer away after the fact: `refund_issued` is 1 for every cancelled order, and `delivery_time_min` is blank whenever an order is cancelled because it is never delivered. The model would be learning from outcomes instead of the risk signals available when the order is placed.



<!-- task11_logistic:start -->
| model                 |   TN |   FP |   FN |   TP |   precision |   recall |     f1 |
|:----------------------|-----:|-----:|-----:|-----:|------------:|---------:|-------:|
| default               | 2232 |    3 |  150 |    7 |      0.7    |   0.0446 | 0.0838 |
| class_weight=balanced | 1607 |  628 |   45 |  112 |      0.1514 |   0.7134 | 0.2497 |

Precision, recall and F1 were recomputed from the matrix cells and match scikit-learn.

|   order_id |   probability |   prediction_at_0.5 |   actual |
|-----------:|--------------:|--------------------:|---------:|
|     100376 |        0.0381 |                   0 |        0 |
|     105045 |        0.0381 |                   0 |        0 |
|     105272 |        0.0185 |                   0 |        0 |
|     104708 |        0.021  |                   0 |        0 |
|     101619 |        0.1448 |                   0 |        1 |
<!-- task11_logistic:end -->


<!-- task12_approaches:start -->
| approach               |   precision |   recall |     f1 |   pr_auc |   roc_auc |   pr_auc_fold_sd |
|:-----------------------|------------:|---------:|-------:|---------:|----------:|-----------------:|
| logistic_default       |      0.3514 |   0.0176 | 0.0334 |   0.206  |    0.7401 |           0.0214 |
| logistic_balanced      |      0.1355 |   0.6485 | 0.2241 |   0.1986 |    0.7375 |           0.0215 |
| logistic_smote         |      0.1335 |   0.6358 | 0.2205 |   0.1987 |    0.7351 |           0.019  |
| random_forest_balanced |      0.1728 |   0.5128 | 0.2583 |   0.2117 |    0.7451 |           0.0222 |
| xgboost_weighted       |      0.1697 |   0.5064 | 0.2541 |   0.1949 |    0.7321 |           0.0196 |

Chosen by the rule (highest mean PR-AUC): **random_forest_balanced**
<!-- task12_approaches:end -->


<!-- task13_trees:start -->
| tree      |   train_pr_auc |   test_pr_auc |    gap |
|:----------|---------------:|--------------:|-------:|
| unlimited |         1      |        0.0787 | 0.9213 |
| pruned    |         0.2111 |        0.1878 | 0.0233 |

- Root Gini by hand 1 - (p0^2 + p1^2) = 0.122292; the tree's root impurity = 0.122292

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__distance_x_heavy_rain <= 2.26
|   |   |   |   |--- num__distance_km <= 0.76
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__distance_km >  0.76
|   |   |   |   |   |--- class: 0
|   |   |   |--- num__distance_x_heavy_rain >  2.26
|   |   |   |   |--- num__avg_prep_min <= 0.19
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__avg_prep_min >  0.19
|   |   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__distance_x_heavy_rain <= 1.66
|   |   |   |   |--- num__promo_used <= 0.44
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__promo_used >  0.44
|   |   |   |   |   |--- class: 0
|   |   |   |--- num__distance_x_heavy_rain >  1.66
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__order_value_inr <= 0.05
|   |   |   |--- num__distance_x_heavy_rain <= 1.92
|   |   |   |   |--- num__order_value_inr <= -0.10
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__order_value_inr >  -0.10
|   |   |   |   |   |--- class: 0
|   |   |   |--- num__distance_x_heavy_rain >  1.92
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.05
|   |   |   |--- num__price_tier <= 0.75
|   |   |   |   |--- num__order_value_inr <= 0.10
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__order_value_inr >  0.10
|   |   |   |   |   |--- class: 0
|   |   |   |--- num__price_tier >  0.75
|   |   |   |   |--- num__order_value_inr <= 0.16
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__order_value_inr >  0.16
|   |   |   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__distance_x_heavy_rain <= 2.88
|   |   |--- num__order_value_inr <= -0.15
|   |   |   |--- num__order_value_inr <= -0.30
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.30
|   |   |   |   |--- num__price_tier <= 0.75
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__price_tier >  0.75
|   |   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.15
|   |   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |   |--- num__hour_sin <= -0.78
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__hour_sin >  -0.78
|   |   |   |   |   |--- class: 0
|   |   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |   |--- class: 0
|   |--- num__distance_x_heavy_rain >  2.88
|   |   |--- class: 0
```
<!-- task13_trees:end -->


<!-- task14_threshold:start -->
- Model: random_forest_balanced. Thresholds 0.05 to 0.95 tried on training out-of-fold probabilities.
- Cheapest threshold: 0.55 (6164.3 INR per 1,000 orders). Tie rule: the lowest threshold wins.
- For comparison on test: flagging nobody costs 7876.25 INR and flagging everyone 14015.47 INR per 1,000 orders.
- Test set at the chosen threshold and at 0.5:

|   threshold |   TN |   FP |   FN |   TP |   precision |   recall |     f1 |   cost_per_1000 |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|----------------:|
|        0.55 | 1919 |  316 |   80 |   77 |      0.1959 |   0.4904 | 0.28   |         5994.98 |
|        0.5  | 1833 |  402 |   71 |   86 |      0.1762 |   0.5478 | 0.2667 |         6082.78 |
<!-- task14_threshold:end -->

## Why the threshold is 0.55
Instead of the default 0.50 we tried thresholds from 0.05 to 0.95 on training out-of-fold predictions and kept the cheapest, 0.55. On the test set it costs 5,994.98 INR per 1,000 orders, less than 0.50 (6,082.78), flagging nobody (7,876.25) or flagging everyone (14,015.47).



<!-- task15_shap:start -->
Global importance (mean |SHAP|, log-odds):

| feature               |   mean_abs_shap |
|:----------------------|----------------:|
| num__distance_km      |          0.5262 |
| num__order_value_inr  |          0.5    |
| cat__payment_mode_cod |          0.4166 |
| num__promo_used       |          0.2719 |
| num__avg_prep_min     |          0.1784 |

Three test orders (contributions are in log-odds; the sum check passed within 1e-4):

| order              |   order_id |   risk |   base_value_log_odds | top_3_contributions                                                                         |
|:-------------------|-----------:|-------:|----------------------:|:--------------------------------------------------------------------------------------------|
| highest risk       |     106784 | 0.9568 |                0.1854 | num__distance_km +1.075, cat__payment_mode_cod +0.675, num__order_value_inr +0.235          |
| nearest the median |     101701 | 0.2422 |                0.1854 | num__order_value_inr -0.531, cat__payment_mode_cod -0.310, cat__cuisine_South Indian -0.242 |
| lowest risk        |     108288 | 0.0059 |                0.1854 | num__order_value_inr -1.856, num__rating -0.846, num__distance_km -0.571                    |
<!-- task15_shap:end -->

## What the SHAP results show
Distance (`num__distance_km`, mean |SHAP| 0.5262), basket value (`num__order_value_inr`, 0.5000) and cash on delivery (`cat__payment_mode_cod`, 0.4166) are the top three drivers of cancellation risk, followed by promo use and the restaurant's average prep time. Single orders confirm it: the highest-risk order (95.7 percent) is pushed up by long distance (+1.075), cash on delivery (+0.675) and basket value, while the lowest-risk order (0.6 percent) is pulled down by its basket value (-1.856), a high rating (-0.846) and a short distance.



<!-- task16_artefact:start -->
- `models/cancel_pipeline.joblib`: 2.67 MB, model random_forest_balanced, threshold 0.55 in `models/cancel_threshold.json`
<!-- task16_artefact:end -->
