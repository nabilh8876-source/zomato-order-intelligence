# Part A: data foundation and statistical audit

## Overview

We started with a messy orders.csv file containing 12,400 rows and cleaned it to build reliable training (9,568 rows) and testing (2,392 rows) files for future models to learn from.

## Data cleaning steps

- Step 1 (Remove Duplicates): Deleted 400 exact copies of orders (keeping only the first one) so we don't count the same order twice. (12,000 rows left)
- Step 2 (Fix Text & Blanks): Cleaned up city names (removing extra spaces, random capital letters, and old spellings like "Bangalore") so each of the 5 cities has one clean name. Turned the text "NA" in 240 weather rows into true blanks, which bumped the missing count from 1,200 to 1,440 as hidden blanks became visible.
- Step 3 (Fix Numbers & Dates): Turned price text (like "INR 1,805") into real numbers so we can calculate averages. Converted two different date styles into real dates using exact formats.
- Step 4 (Remove Impossible Orders): Deleted 25 orders with 0 items and 15 orders with negative distances because they can't happen in real life. (11,960 rows left)
- Step 5 (Flag Extreme Prices): Used the training data to find outlier price limits (-589 to 2,059). We flagged 124 training and 30 testing orders that fell outside this range, but kept them because Part C needs them.
- Step 6 (Fill Missing Values): Filled all remaining blanks using typical numbers from the training set:
  - Distance: 3.56 km (median)
  - Prep time: 18.2 min (median)
  - Rider load: 2 orders (median)
  - Weather: "clear" (most common)
  - (Result: 0 missing values left)

## Common traps avoided

- Accidentally Deleting Blanks: Writing a rule to "keep distance ≥ 0" treats blank distances as a "no" and silently deletes 479 good orders. Instead, we only removed distance < 0.
- Letting Pandas Guess Dates: Never let pandas guess date formats, or 05/03/2026 could be read as May 3 instead of March 5.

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


## Data checks and splitting (Tasks 3 & 4)

- Task 3 (Safety Checks): Added assert checks to stop the script immediately if any rule broke (no duplicates, exactly 5 cities, items ≥ 1, distance > 0, dates between Jan–Apr 2026, and numeric prices). Everything passed.
- Task 4 (Train/Test Split): Split the data before calculating medians or outlier limits so the test set stays completely unseen, giving us an honest score with no data leakage. Used stratified splitting so both sets have almost the exact same cancellation rate (6.54% train vs. 6.56% test).

<!-- task4_numbers:start -->
- Train rows: 9568 | Test rows: 2392
- Cancel rate: train 0.0654, test 0.0656
- Outlier fences from the training set (INR): -589.0 to 2059.0
- Orders flagged as value outliers: 124 in train, 30 in test
- Fill values from the training set: {'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0, 'weather': 'clear'}
<!-- task4_numbers:end -->


## Key patterns and validation (Tasks 5, 6, & 7)

- Task 5 (Weather & City Trends):
  - Clear weather averages 51.5 min delivery time. Rain adds +6 min, and heavy rain adds +14 min.
  - Heavy rain roughly doubles cancellations (12–16% vs. 5–7% otherwise).
  - About 30% of orders take over an hour in every city—meaning the city itself makes very little difference.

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


- Task 6 (Math Double-Check): Rebuilt the summary tables using NumPy matrix math instead of pandas. The biggest gap was tiny (2.8e-14, just computer rounding), proving both methods give the right answer.

<!-- task6_numpy_check:start -->
- Largest absolute difference between NumPy and pandas: means 2.842170943040401e-14, percentages 0.0
<!-- task6_numpy_check:end -->


- Task 7 (Skew, Links, & Quality):
  - Skewness: Order values had a few huge baskets creating a long right tail (skew 10.58, reduced to 0.67 after log1p). Delivery time had a slight skew (0.72, reduced to −0.07).
  - Strongest Links: Delivery time connects most strongly to distance (0.78), followed by prep time (0.37) and rider load (0.19).
  - Data Quality Summary:
    - Accuracy: 440 rows (duplicates, 0 items, negative distances)
    - Completeness: 1,432 rows (blanks and "NA" text)
    - Consistency: 4,574 rows (1,481 city spellings, 1,254 text prices, 2,484 day-first dates)
    - Timeliness: 0 rows (all dates inside Jan–Apr 2026)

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


## Hypothesis tests and business decisions (Task 8)

- (i) Clear Weather vs. Rain Delivery Times:
  - H₀ (Null): Delivery times are the same in clear weather and rain.
  - H₁ (Alternative): Delivery times are different.
  - Result: The Shapiro-Wilk test shows the data isn't normal, so we used the Mann-Whitney U test (p ≈ 4 × 10⁻¹⁵ < 0.05). Reject H₀.
  - Business Decision: Rain slows deliveries down. Show longer ETAs to customers and bring in extra riders when it rains.
- (ii) Delivery Times Across the 5 Cities:
  - H₀ (Null): All 5 cities have the same delivery times.
  - H₁ (Alternative): At least one city is different.
  - Result: Kruskal-Wallis test gave p ≈ 0.56. Do not reject H₀.
  - Business Decision: Because delivery times behave similarly everywhere, one single model can serve all 5 cities.
- (iii) Payment Method vs. Cancellations:
  - H₀ (Null): Payment method and order cancellations are not linked.
  - H₁ (Alternative): Payment method and cancellations are linked.
  - Result: Chi-square test gave p ≈ 3 × 10⁻³⁹. Reject H₀. Cash on Delivery (COD) had 247 cancellations vs. 119 expected (about double).
  - Business Decision: Confirm COD orders with customers before the kitchen starts cooking. (Keep in mind: a link doesn't automatically prove one causes the other).
- (iv) 95% Confidence Interval & Errors:
  - Interval (53.62 to 54.21 min): If we repeated this sampling process over and over, this method would catch the true average delivery time in 95% of samples. (It does not mean "there is a 95% chance this specific interval is right").
  - Type I Error (Test i): Saying rain slows deliveries when it actually doesn't → money wasted on extra riders.
  - Type II Error (Test i): Missing a real rain delay → late orders and unhappy customers.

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
