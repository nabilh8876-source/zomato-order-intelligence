

<!-- task1_k_table:start -->
|   K |   inertia |   dunn_index |
|----:|----------:|-------------:|
|   2 |    3587   |       0.174  |
|   3 |     900.6 |       0.3342 |
|   4 |     811.8 |       0.0108 |
|   5 |     741.8 |       0.0138 |
|   6 |     702.1 |       0.0282 |
|   7 |     667.2 |       0.0282 |

Chosen K: 3
<!-- task1_k_table:end -->

## Why K = 3
The elbow is clear at K = 3: inertia falls from 3,587 at K = 2 to 900.6 at K = 3 and then only slowly (811.8 at K = 4). K = 3 also has by far the highest Dunn index (0.3342, against 0.174 at K = 2 and below 0.03 for K = 4 to 7), so the three groups are compact and well separated.



<!-- task2_profiles:start -->
|   segment |   customers |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share |
|----------:|------------:|-----------------:|----------------------:|--------------:|-------------------:|
|         0 |         338 |             5.08 |                647.27 |          0.15 |               0.4  |
|         1 |         842 |             3.06 |                280.62 |          0.1  |               0.05 |
|         2 |         620 |             9.01 |                421.31 |          0.45 |               0.1  |
<!-- task2_profiles:end -->

## Segments and actions
- Segment 0, "Late-night premium" (338 customers): the highest basket value (647 INR) and 40 percent late-night orders. Action: late-night promotions of premium restaurants and faster late-night delivery.
- Segment 1, "Occasional light users" (842 customers): about 3 orders a month at 281 INR, rarely late at night or on promo. Action: free-delivery nudges and re-engagement offers to raise frequency.
- Segment 2, "Frequent deal seekers" (620 customers): about 9 orders a month and 45 percent promo use. Action: a loyalty programme that rewards frequency, so they stay without needing ever-larger discounts.



<!-- task2_pca:start -->
| component   |   explained_variance_ratio |   cumulative |
|:------------|---------------------------:|-------------:|
| PC1         |                     0.5341 |       0.5341 |
| PC2         |                     0.4046 |       0.9387 |
| PC3         |                     0.0337 |       0.9724 |
| PC4         |                     0.0276 |       1      |

Components needed for 95% of the variance: 3

Centroids in PCA space:

|   segment |    pc1 |   pc2 |
|----------:|-------:|------:|
|         0 |  1.434 |  2.23 |
|         1 | -1.511 |  0.04 |
|         2 |  1.27  | -1.27 |
<!-- task2_pca:end -->

## PCA limitation
Two components keep 93.87 percent of the variance and three are needed for 95 percent, so a 2-D plot hides some differences: segments that look close in 2-D may be separated along PC3 and PC4. The components are also mixtures of the four features, so they are harder to explain to a business team than the original columns.



<!-- task3_detectors:start -->
- Recall denominator: the 120 planted anomalies still present after cleaning (out of 120), in 11960 orders (train + test, blanks filled with medians).

| method                                       |   flagged |   true_positives |   precision |   recall |     f1 |
|:---------------------------------------------|----------:|-----------------:|------------:|---------:|-------:|
| |z| > 3 on order_value_inr                   |       120 |              120 |      1      |    1     | 1      |
| IQR fences on order_value_inr (-584 to 2052) |       156 |              120 |      0.7692 |    1     | 0.8696 |
| IsolationForest, contamination 0.01          |       120 |              117 |      0.975  |    0.975 | 0.975  |
<!-- task3_detectors:end -->


<!-- task4_sensitivity:start -->
| method                               |   flagged |   true_positives |   precision |   recall |     f1 |
|:-------------------------------------|----------:|-----------------:|------------:|---------:|-------:|
| IsolationForest, contamination 0.005 |        60 |               60 |       1     |    0.5   | 0.6667 |
| IsolationForest, contamination 0.01  |       120 |              117 |       0.975 |    0.975 | 0.975  |
| IsolationForest, contamination 0.02  |       240 |              120 |       0.5   |    1     | 0.6667 |
<!-- task4_sensitivity:end -->

## Which method to deploy
On my own table the z-score rule on `order_value_inr` is the best here: it flagged 120 orders, all 120 planted anomalies (F1 1.0), while the IQR fences over-flag (156 flagged, precision 0.77) and the isolation forest at 0.01 finds 117 (F1 0.975); at 0.005 it misses half and at 0.02 precision drops to 0.5. A z-score rule fails when the data are strongly skewed or when many extreme values inflate the mean and standard deviation and mask each other. Those conditions are present (order_value_inr skewness 10.578 in Part A), but the planted baskets are so extreme that they still exceed |z| > 3. I would deploy the z-score rule for very large baskets and keep the isolation forest as a check for unusual combinations across the five features.



<!-- task5_cf:start -->
- Sparsity: 1 - 19694 / (3000 x 80) = 0.9179
- Held-out 20% (3939 ratings): RMSE global mean 1.1751, item-based CF 1.0055

|   user_id | top_5_restaurants   | predicted_ratings                 |
|----------:|:--------------------|:----------------------------------|
|         1 | 71, 58, 56, 46, 6   | 2.469, 2.344, 2.289, 2.282, 2.279 |
|         2 | 42, 68, 10, 8, 59   | 4.782, 4.724, 4.699, 4.680, 4.645 |
|         3 | 1, 11, 12, 13, 14   | 4.000, 4.000, 4.000, 4.000, 4.000 |
<!-- task5_cf:end -->
