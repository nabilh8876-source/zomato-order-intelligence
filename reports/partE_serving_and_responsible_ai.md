

<!-- task5_drift:start -->
- Reference: data/train.csv (9568 rows; weather missing in 193). Test: 2392 rows (weather missing in 46).
- Shifted copy: distance_km + 4, heavy_rain 184 -> 598 of 2392 rows (414 relabelled, seed 42).
- PSI flags: below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant.

Test set vs training:

| feature         |   ks_statistic |   ks_p_value |    psi |   bins_used | flag     | note                                         |
|:----------------|---------------:|-------------:|-------:|------------:|:---------|:---------------------------------------------|
| items           |         0.008  |       0.9996 | 0.0007 |           6 | no drift |                                              |
| order_value_inr |         0.0133 |       0.8861 | 0.0017 |          10 | no drift |                                              |
| distance_km     |         0.0142 |       0.8471 | 0.0031 |          10 | no drift |                                              |
| prep_time_min   |         0.0144 |       0.8324 | 0.003  |          10 | no drift | not a model feature                          |
| rider_load      |         0.0048 |       1      | 0.0009 |           5 | no drift | not a model feature                          |
| promo_used      |         0.008  |       0.9996 | 0      |           1 | no drift |                                              |
| weather         |       nan      |     nan      | 0.0007 |           4 | no drift | categories: clear, rain, heavy_rain, missing |

Shifted copy vs training:

| feature         |   ks_statistic |   ks_p_value |    psi |   bins_used | flag        | note                                         |
|:----------------|---------------:|-------------:|-------:|------------:|:------------|:---------------------------------------------|
| items           |         0.008  |       0.9996 | 0.0007 |           6 | no drift    |                                              |
| order_value_inr |         0.0133 |       0.8861 | 0.0017 |          10 | no drift    |                                              |
| distance_km     |         0.6178 |       0      | 4.8945 |          10 | significant |                                              |
| prep_time_min   |         0.0144 |       0.8324 | 0.003  |          10 | no drift    | not a model feature                          |
| rider_load      |         0.0048 |       1      | 0.0009 |           5 | no drift    | not a model feature                          |
| promo_used      |         0.008  |       0.9996 | 0      |           1 | no drift    |                                              |
| weather         |       nan      |     nan      | 0.2328 |           4 | significant | categories: clear, rain, heavy_rain, missing |
<!-- task5_drift:end -->

## Retraining rule
Retrain the models whenever the PSI of any monitored input is above 0.2 (as for `distance_km` at 4.8945 and `weather` at 0.2328 in the shifted check). If PSI is between 0.1 and 0.2, put the feature on watch and collect fresh labelled orders so the model can be retrained before accuracy drops.



<!-- task6_fairness:start -->
Threshold 0.55 on the test set.

| city      |   orders |   cancellations |   flagged |   TP |   FP |   selection_rate |   true_positive_rate |   false_positive_rate |   precision |
|:----------|---------:|----------------:|----------:|-----:|-----:|-----------------:|---------------------:|----------------------:|------------:|
| Bengaluru |      518 |              33 |        79 |   10 |   69 |           0.1525 |               0.303  |                0.1423 |      0.1266 |
| Delhi     |      450 |              25 |        66 |   14 |   52 |           0.1467 |               0.56   |                0.1224 |      0.2121 |
| Hyderabad |      426 |              29 |        69 |   17 |   52 |           0.162  |               0.5862 |                0.131  |      0.2464 |
| Mumbai    |      525 |              29 |       103 |   18 |   85 |           0.1962 |               0.6207 |                0.1714 |      0.1748 |
| Pune      |      473 |              41 |        76 |   18 |   58 |           0.1607 |               0.439  |                0.1343 |      0.2368 |

- Demographic parity difference (max - min selection rate): 0.0495
- Equal-opportunity difference (max - min true-positive rate): 0.3177
- Selection ratio (min / max selection rate): 0.748 - below 0.80, flagged
<!-- task6_fairness:end -->

## Fairness fix
The city selection ratio is 0.748 (Delhi flagged at 14.67 percent against Mumbai at 19.62 percent), below the 0.80 four-fifths rule. One mitigation is a threshold per city, tuned so every city is flagged at a similar rate and Bengaluru's true-positive rate (0.303) moves closer to the others; the alternative is to drop `city` as a feature and check that the gap shrinks.



<!-- task6_oversight:start -->
- Lower cut: the cost-optimal threshold 0.55. Upper cut: 0.71, from the same sweep on training out-of-fold probabilities with an assumed INR 40 per human call (instead of INR 15 per message).

| risk_band      | action                         |   orders_per_1000 |   cancellations_per_1000 |   action_cost_inr_per_1000 |
|:---------------|:-------------------------------|------------------:|-------------------------:|---------------------------:|
| below 0.55     | no action                      |             835.7 |                     33.4 |                        0   |
| 0.55 to 0.71   | proactive confirmation message |             125   |                     19.6 |                     1875   |
| 0.71 and above | human support call             |              39.3 |                     12.5 |                     1571.9 |
<!-- task6_oversight:end -->


<!-- task6_privacy:start -->
| file              | columns                                                                                                                           | class             | reason                                                          |
|:------------------|:----------------------------------------------------------------------------------------------------------------------------------|:------------------|:----------------------------------------------------------------|
| orders.csv        | order_id                                                                                                                          | direct identifier | points to one order and, through it, one customer               |
| orders.csv        | customer_id                                                                                                                       | direct identifier | points to one customer                                          |
| orders.csv        | restaurant_id                                                                                                                     | quasi-identifier  | with time and city it narrows down who ordered                  |
| orders.csv        | order_ts                                                                                                                          | quasi-identifier  | exact times can single out a person when combined               |
| orders.csv        | city                                                                                                                              | quasi-identifier  | location, identifying in combination                            |
| orders.csv        | distance_km                                                                                                                       | quasi-identifier  | hints at where the customer lives relative to the restaurant    |
| orders.csv        | items, order_value_inr, prep_time_min, rider_load, weather, payment_mode, promo_used, delivery_time_min, cancelled, refund_issued | non-identifying   | order facts with no link to a person on their own               |
| restaurants.csv   | restaurant_id, cuisine, rating, avg_prep_min, price_tier                                                                          | non-identifying   | about businesses, not people                                    |
| customers.csv     | customer_id                                                                                                                       | direct identifier | points to one customer                                          |
| customers.csv     | city, monthly_orders, avg_order_value_inr, promo_share, late_night_share                                                          | quasi-identifier  | a behaviour profile that can single out a person in combination |
| interactions.csv  | user_id                                                                                                                           | direct identifier | points to one user                                              |
| interactions.csv  | restaurant_id                                                                                                                     | quasi-identifier  | the set of rated restaurants can re-identify a user             |
| interactions.csv  | rating                                                                                                                            | non-identifying   | a score on its own                                              |
| tickets.csv       | ticket_id                                                                                                                         | direct identifier | points to one ticket and its sender                             |
| tickets.csv       | text                                                                                                                              | quasi-identifier  | free text can contain names, numbers or addresses               |
| tickets.csv       | category                                                                                                                          | non-identifying   | a label                                                         |
| anomaly_truth.csv | order_id                                                                                                                          | direct identifier | points to one order                                             |
| help_center.json  | doc_id, text                                                                                                                      | non-identifying   | public policy text                                              |
| golden_set.json   | question, expected_doc_id                                                                                                         | non-identifying   | test questions written for evaluation                           |
<!-- task6_privacy:end -->
