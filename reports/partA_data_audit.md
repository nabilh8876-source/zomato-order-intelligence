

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
