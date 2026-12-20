# Model card: delivery-time (ETA) model

## Intended use
Estimate the delivery time in minutes shown to a customer when an order is placed. Not for judging riders or restaurants.

## Training data
`data/train.csv` from Part A: 9,568 cleaned orders (Jan-Apr 2026, five cities), split 80/20 with seed 42. Inputs known at order time only: restaurant, order time, city, items, basket value, distance, weather, payment mode, promo flag, plus restaurant details. prep_time_min and rider_load are excluded because they are unknown when the estimate is made.

## Metrics
Overall and per-city test results are below (refreshed by `scripts/partE_responsible_ai.py`).

<!-- metrics:start -->
- Model: Lasso pipeline in models/eta_pipeline.joblib
- Test RMSE 6.105 min, MAE 4.658 min (2392 test orders)

| city      |   test_rmse |
|:----------|------------:|
| Bengaluru |       5.906 |
| Delhi     |       5.905 |
| Hyderabad |       5.88  |
| Mumbai    |       6.098 |
| Pune      |       6.685 |
<!-- metrics:end -->

## Limitations
- Synthetic data from four months; real seasons, festivals and new cities are not covered.
- Linear model: interactions beyond the engineered ones are missed; Pune has the highest error.
- Errors grow if the weather or distance mix drifts (see the drift check).

## Ethical considerations
- An estimate that is often too short in some cities would mislead those customers; per-city error is monitored.
- No personal data is used as an input; customer_id is excluded.
