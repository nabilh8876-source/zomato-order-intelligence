

<!-- cleaning_log:start -->
| step                      |   rows |   missing_cells |
|:--------------------------|-------:|----------------:|
| raw                       |  12400 |            1245 |
| 1. remove duplicates      |  12000 |            1200 |
| 2. standardise text       |  12000 |            1440 |
| 3. fix types              |  12000 |            1440 |
| 4. remove impossible rows |  11960 |            1437 |
| 5. flag value outliers    |  11960 |            1437 |
| 6. fill missing values    |  11960 |               0 |
<!-- cleaning_log:end -->


<!-- task4_numbers:start -->
- Train rows: 9568 | Test rows: 2392
- Cancel rate: train 0.0654, test 0.0656
- Outlier fences from the training set (INR): -589.0 to 2059.0
- Orders flagged as value outliers: 124 in train, 30 in test
- Fill values from the training set: {'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0, 'weather': 'clear'}
<!-- task4_numbers:end -->


<!-- task5_city_weather:start -->
| city      | weather    |   mean_delivery_min |   orders |   cancel_rate |
|:----------|:-----------|--------------------:|---------:|--------------:|
| Bengaluru | clear      |             51.683  |     1332 |        0.0593 |
| Bengaluru | heavy_rain |             65.6164 |      140 |        0.1643 |
| Bengaluru | rain       |             57.9879 |      420 |        0.0524 |
| Delhi     | clear      |             51.3877 |     1304 |        0.0521 |
| Delhi     | heavy_rain |             64.7141 |      149 |        0.1342 |
| Delhi     | rain       |             57.2132 |      409 |        0.0465 |
| Hyderabad | clear      |             51.418  |     1249 |        0.0568 |
| Hyderabad | heavy_rain |             65.8387 |      119 |        0.1176 |
| Hyderabad | rain       |             56.6504 |      365 |        0.063  |
| Mumbai    | clear      |             51.4955 |     1502 |        0.0732 |
| Mumbai    | heavy_rain |             64.6113 |      186 |        0.1344 |
| Mumbai    | rain       |             58.1499 |      431 |        0.0742 |
| Pune      | clear      |             51.6214 |     1372 |        0.051  |
| Pune      | heavy_rain |             67.6938 |      162 |        0.1605 |
| Pune      | rain       |             57.2152 |      428 |        0.0561 |
<!-- task5_city_weather:end -->


<!-- task5_over_60:start -->
| city      |   pct_over_60_min |
|:----------|------------------:|
| Bengaluru |             30.29 |
| Delhi     |             30.72 |
| Hyderabad |             29.2  |
| Mumbai    |             30.11 |
| Pune      |             30.02 |
<!-- task5_over_60:end -->


<!-- task6_numpy_check:start -->
- Largest absolute difference between NumPy and pandas: means 2.842170943040401e-14, percentages 0.0
<!-- task6_numpy_check:end -->


<!-- task7_skewness:start -->
| column            |   skew_raw |   skew_after_log1p |
|:------------------|-----------:|-------------------:|
| delivery_time_min |      0.717 |             -0.073 |
| order_value_inr   |     10.578 |              0.674 |
<!-- task7_skewness:end -->


<!-- task7_correlations:start -->
| feature       |   correlation |
|:--------------|--------------:|
| distance_km   |         0.782 |
| prep_time_min |         0.37  |
| rider_load    |         0.191 |
<!-- task7_correlations:end -->


<!-- task7_quality:start -->
| dimension    | defect                                                                                              |   affected_rows | fixed_by                                                                         |
|:-------------|:----------------------------------------------------------------------------------------------------|----------------:|:---------------------------------------------------------------------------------|
| accuracy     | 400 exact duplicate rows, 25 orders with 0 items, 15 negative distances                             |             440 | step 1 (duplicates), step 4 (impossible values)                                  |
| completeness | missing distance, prep time, rider load or weather (including the text NA)                          |            1432 | step 2 (NA text to a real blank), task 4 (filled with training medians and mode) |
| consistency  | 1481 city values not one of the five exact names, 1254 prices written as text, 2484 day-first dates |            4574 | step 2 (city names), step 3 (prices and dates)                                   |
| timeliness   | order times unreadable or outside 1 Jan to 30 Apr 2026: none found                                  |               0 | no step needed                                                                   |
<!-- task7_quality:end -->


<!-- task8_tests:start -->
| test                              | H0                                            | H1                        | method                          |   statistic |     p_value | decision         |
|:----------------------------------|:----------------------------------------------|:--------------------------|:--------------------------------|------------:|------------:|:-----------------|
| i. clear vs rain delivery time    | same distribution of delivery time            | different distributions   | Mann-Whitney U                  |   89128.5   | 3.99596e-15 | reject H0        |
| ii. delivery time across 5 cities | all five cities have the same delivery time   | at least one city differs | Kruskal-Wallis                  |       2.994 | 0.558898    | do not reject H0 |
| iii. payment mode vs cancelled    | payment mode and cancellation are independent | they are associated       | chi-square test of independence |     182.225 | 2.91723e-39 | reject H0        |
<!-- task8_tests:end -->


<!-- task8_observed:start -->
| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |
<!-- task8_observed:end -->


<!-- task8_expected:start -->
| payment_mode   |      0 |     1 |
|:---------------|-------:|------:|
| card           | 1810.3 | 126.7 |
| cod            | 1701.9 | 119.1 |
| upi            | 4577.5 | 320.5 |
| wallet         |  852.3 |  59.7 |
<!-- task8_expected:end -->


<!-- task8_ci:start -->
- Mean delivery time 53.92 min, 95% CI 53.62 to 54.21 min (n = 9568)
<!-- task8_ci:end -->
