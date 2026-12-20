

<!-- task1_framing:start -->
- Target: `delivery_time_min` (regression), measured by RMSE in minutes.
- Baseline: the training mean (53.92 min) for every order. Test RMSE 14.750 (reporting figure only).
- Success criterion: final test RMSE at most 10.325 min, 30% below the baseline.
<!-- task1_framing:end -->


<!-- task2_leakage:start -->
| column            | decision   | reason                                                                                   |
|:------------------|:-----------|:-----------------------------------------------------------------------------------------|
| order_id          | excluded   | an identifier; it carries no information about delivery time                             |
| customer_id       | excluded   | an identifier; customer details are not used for the estimate                            |
| delivery_time_min | excluded   | the target itself                                                                        |
| cancelled         | excluded   | known only after the order; an outcome, not an input                                     |
| refund_issued     | excluded   | known only after the order, and it follows cancellation                                  |
| is_value_outlier  | excluded   | an audit flag added in Part A, not a property of the order                               |
| prep_time_min     | excluded   | actual kitchen time is known only after cooking; the restaurant's avg_prep_min stands in |
| rider_load        | excluded   | no rider is assigned yet when the customer sees the estimate                             |
<!-- task2_leakage:end -->

## What the leakage register shows
The register removes columns that are identifiers (`order_id`, `customer_id`), audit flags (`is_value_outlier`) or outcomes known only after the order (`delivery_time_min`, `cancelled`, `refund_issued`). It also drops actual kitchen time (`prep_time_min`) and `rider_load`, using the restaurant's average prep time instead, because no food is cooked and no rider is assigned when the ETA is shown. The operational variant that includes them reaches CV RMSE 4.962 min, which shows how much future information they would leak.



<!-- task2_rank:start -->
- Rank check: rank 30, columns + 1 = 30 (they match)
<!-- task2_rank:end -->


<!-- task3_knn:start -->
|   k |   mean_cv_rmse |
|----:|---------------:|
|   3 |          8.461 |
|   5 |          8.013 |
|   7 |          7.849 |
|   9 |          7.753 |
|  11 |          7.723 |
|  13 |          7.708 |
|  15 |          7.712 |
|  17 |          7.715 |
|  19 |          7.725 |
|  21 |          7.72  |
|  23 |          7.731 |
|  25 |          7.749 |
|  27 |          7.769 |
|  29 |          7.781 |
|  31 |          7.8   |

Best k: 13
<!-- task3_knn:end -->


<!-- task3_linear_top3:start -->
| feature                 |   coefficient_min |
|:------------------------|------------------:|
| cat__weather_heavy_rain |            13.889 |
| num__distance_km        |            11.23  |
| cat__weather_rain       |             5.949 |
<!-- task3_linear_top3:end -->


<!-- task4_regularised:start -->
| model      | best_params                         |   cv_rmse |
|:-----------|:------------------------------------|----------:|
| ridge      | {"alpha": 1.0}                      |     5.989 |
| lasso      | {"alpha": 0.01}                     |     5.986 |
| elasticnet | {"alpha": 0.00316, "l1_ratio": 0.8} |     5.988 |

Lasso coefficients exactly zero: 4 (cat__city_Mumbai, cat__payment_mode_cod, cat__payment_mode_wallet, cat__distance_band_3-7 km)
<!-- task4_regularised:end -->


<!-- task5_trees:start -->
- Random forest (300 trees, fitted on tr): out-of-bag R2 0.8082, validation R2 0.8036
- XGBoost early stopping on val: best_iteration 127, so refits use n_estimators = 128
<!-- task5_trees:end -->


<!-- task5_importance:start -->
|   rank | built_in_feature          |   built_in_gain_share | permutation_feature       |   rmse_increase_min |
|-------:|:--------------------------|----------------------:|:--------------------------|--------------------:|
|      1 | cat__distance_band_0-3 km |                0.385  | num__distance_km          |               8.508 |
|      2 | num__distance_km          |                0.1692 | num__avg_prep_min         |               2.901 |
|      3 | cat__distance_band_3-7 km |                0.1375 | cat__weather_clear        |               1.155 |
|      4 | cat__distance_band_7+ km  |                0.0615 | num__is_peak              |               0.82  |
|      5 | cat__weather_clear        |                0.0414 | cat__distance_band_0-3 km |               0.346 |
<!-- task5_importance:end -->

## What the importance table says
This table comes from the XGBoost model fitted on the training part (not the served lasso). Distance matters most by far: shuffling `num__distance_km` raises the RMSE by 8.508 min, followed by the restaurant's average prep time (+2.901), clear weather (+1.155) and peak hours (+0.820). The built-in gain ranking tells the same story, with distance and the distance bands in the top places. This also explains why orders with missing distance have a much higher test RMSE (14.224 min against 5 to 7 min when distance is known).



<!-- task6_log:start -->
| run_id                   | model                 | params_json                                                                                                                 |   cv_rmse_mean |   cv_rmse_std |   val_rmse |   test_rmse |   test_mae |   test_r2 | notes                                                                                  |
|:-------------------------|:----------------------|:----------------------------------------------------------------------------------------------------------------------------|---------------:|--------------:|-----------:|------------:|-----------:|----------:|:---------------------------------------------------------------------------------------|
| linear                   | LinearRegression      | {}                                                                                                                          |         5.989  |        0.1581 |     6.0165 |     nan     |   nan      |  nan      | plain least squares                                                                    |
| knn_best                 | KNeighborsRegressor   | {"n_neighbors": 13}                                                                                                         |         7.7085 |        0.2387 |     7.659  |     nan     |   nan      |  nan      | k with the lowest mean CV RMSE                                                         |
| ridge                    | Ridge                 | {"alpha": 1.0}                                                                                                              |         5.989  |        0.1584 |     6.0163 |     nan     |   nan      |  nan      | GridSearchCV                                                                           |
| lasso                    | Lasso                 | {"alpha": 0.01}                                                                                                             |         5.9856 |        0.1577 |     6.0117 |     nan     |   nan      |  nan      | GridSearchCV                                                                           |
| elasticnet               | ElasticNet            | {"alpha": 0.0031622776601683794, "l1_ratio": 0.8}                                                                           |         5.9884 |        0.1595 |     6.0146 |     nan     |   nan      |  nan      | GridSearchCV                                                                           |
| random_forest            | RandomForestRegressor | {"n_estimators": 300}                                                                                                       |         6.369  |        0.1514 |     6.3416 |     nan     |   nan      |  nan      | unlimited trees; too large to save                                                     |
| random_forest_small      | RandomForestRegressor | {"n_estimators": 200, "min_samples_leaf": 10}                                                                               |         6.2444 |        0.1298 |     6.2336 |     nan     |   nan      |  nan      | size-limited                                                                           |
| xgboost_early_stopped    | XGBRegressor          | {"n_estimators": 128, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42} |         6.0866 |        0.1564 |     6.0963 |     nan     |   nan      |  nan      | n_estimators = best_iteration + 1                                                      |
| grid_search_best         | XGBRegressor          | {"max_depth": 4, "min_child_weight": 5}                                                                                     |         6.0852 |        0.1563 |     6.0928 |     nan     |   nan      |  nan      | GridSearchCV over XGBoost                                                              |
| random_search_best       | RandomForestRegressor | {"min_samples_leaf": 5, "max_features": 1.0, "max_depth": 8}                                                                |         6.2348 |        0.132  |     6.2076 |     nan     |   nan      |  nan      | RandomizedSearchCV over random forest, n_iter=20                                       |
| variant_raw_features     | XGBRegressor          | {"n_estimators": 128, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42} |         6.5686 |        0.1449 |     6.565  |     nan     |   nan      |  nan      | feature variant: no engineered features                                                |
| variant_plus_operational | XGBRegressor          | {"n_estimators": 128, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42} |         4.9618 |        0.1403 |     4.9458 |     nan     |   nan      |  nan      | feature variant: adds prep_time_min and rider_load, which are unknown at estimate time |
| FINAL                    | Lasso                 | {"alpha": 0.01}                                                                                                             |         5.9856 |        0.1577 |     6.0117 |       6.105 |     4.6581 |    0.8287 | chosen: lasso, refit on the full training set                                          |
<!-- task6_log:end -->


<!-- task6_final:start -->
- Chosen model: lasso (lowest mean CV RMSE among models that can ship)
- Test RMSE 6.105, MAE 4.658, R2 0.8287
- 58.6% below the baseline test RMSE of 14.750; success criterion met: True
- data_version (SHA-256 of data/train.csv): 00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d
<!-- task6_final:end -->

## Why we chose lasso
We chose lasso (alpha 0.01) because it had the lowest cross-validation RMSE (5.986 min) among the models that can ship. On the test set it reached RMSE 6.105 min, 58.6 percent better than the 14.750 min baseline and well inside the 10.325 min target. It sets 4 unhelpful features to zero and fits in a 4.0 KB file, unlike the unlimited random forest, which is too large to save, or the operational variant, which uses information we do not have at estimate time.



<!-- task7_residuals:start -->
- Residual (actual - predicted) on test: mean 0.008 min, SD 6.106 min
<!-- task7_residuals:end -->


<!-- task7_city:start -->
| city      |   orders |   rmse |   residual_sd |
|:----------|---------:|-------:|--------------:|
| Bengaluru |      518 |  5.906 |         5.911 |
| Delhi     |      450 |  5.905 |         5.908 |
| Hyderabad |      426 |  5.88  |         5.886 |
| Mumbai    |      525 |  6.098 |         6.103 |
| Pune      |      473 |  6.685 |         6.677 |
<!-- task7_city:end -->


<!-- task7_distance:start -->
Distance bands: 0-3 km, 3-7 km, more than 7 km, plus orders with no distance.

| distance_segment   |   orders |   rmse |   residual_sd |
|:-------------------|---------:|-------:|--------------:|
| 0-3 km             |      950 |  5.072 |         5.073 |
| 3-7 km             |     1021 |  5.495 |         5.495 |
| 7+ km              |      330 |  6.847 |         6.851 |
| distance missing   |       91 | 14.224 |        14.303 |
<!-- task7_distance:end -->


<!-- task8_artefact:start -->
- File: `models/eta_pipeline.joblib`, 4.0 KB (limit 25 MB)
- SHA-256: 0c0587472d1fda77389e437516d2e53762a152845646ed270707074a0a7c4450

|   order_id |   actual |   predicted |
|-----------:|---------:|------------:|
|     100376 |     44   |       51.7  |
|     105045 |     60.5 |       49.65 |
|     105272 |     57   |       59.14 |
|     104708 |     38.6 |       40.92 |
|     101619 |     58   |       49.18 |
<!-- task8_artefact:end -->
