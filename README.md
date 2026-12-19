# Zomato Order Intelligence Platform

Delivery-time, cancellation-risk and support-assistant system built on synthetic Zomato-style data (Masai School capstone).

## Status
- Part A: data cleaning, audit, tables and hypothesis tests (`reports/partA_data_audit.md`)
- Part B Stage 1: delivery-time (ETA) model (`reports/partB_eta_model.md`, `models/eta_pipeline.joblib`)

## Layout
- `data/` - the generator (`generate_data.py`), the files it writes, and the cleaned and split files from Part A
- `src/` - reusable code: `cleaning.py` (Part A), `features.py` (Part B features), `utils.py` (report helper)
- `scripts/` - one runner per step, listed below
- `reports/` - write-ups; tables between `<!-- name:start -->` and `<!-- name:end -->` markers are refreshed by the scripts
- `experiments/experiment_log.csv` - every ETA model run
- `models/` - saved pipelines

## How to reproduce
Python 3.12, from the repo root. Each line shows the last line the command prints.

~~~
pip install -r requirements.txt
python data/generate_data.py                           # interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
PYTHONPATH=. python scripts/partA_clean_and_audit.py   # Wrote reports/partA_data_audit.md
PYTHONPATH=. python scripts/partA_tables_and_tests.py  # Wrote the Task 7 and 8 tables to reports/partA_data_audit.md
PYTHONPATH=. python scripts/partB_eta.py               # Wrote reports/partB_eta_model.md and experiments/experiment_log.csv
~~~

Key results: 11,960 cleaned rows (train 9,568 / test 2,392); ETA model test RMSE 6.105 min against a 14.750 min baseline.
On Windows PowerShell, run `$env:PYTHONPATH="."` once instead of the `PYTHONPATH=.` prefix.

## Data dictionary: orders.csv (16 columns)
| column | meaning |
|---|---|
| order_id | unique order number |
| customer_id | the customer who placed the order (links to customers.csv) |
| restaurant_id | the restaurant that prepared the order (links to restaurants.csv) |
| order_ts | date and time the order was placed (Jan-Apr 2026) |
| city | city of the order: Bengaluru, Mumbai, Delhi, Hyderabad or Pune |
| items | number of items in the basket |
| order_value_inr | basket value in rupees |
| distance_km | delivery distance in km |
| prep_time_min | actual kitchen preparation time in minutes |
| rider_load | number of orders the rider was carrying |
| weather | clear, rain or heavy_rain |
| payment_mode | upi, card, cod (cash on delivery) or wallet |
| promo_used | 1 if a promo code was used, otherwise 0 |
| delivery_time_min | minutes from order to delivery (the ETA target) |
| cancelled | 1 if the order was cancelled, otherwise 0 (the cancellation target) |
| refund_issued | 1 if a refund was issued; always 1 for cancelled orders, so it leaks the cancellation |

## Other data files
- `restaurants.csv` - 240 restaurants: cuisine, rating, avg_prep_min, price_tier
- `customers.csv` - 1,800 customers: home city, monthly_orders, avg_order_value_inr, promo_share, late_night_share
- `interactions.csv` - a separate ratings panel: 3,000 users x 80 restaurants, about 92% empty (user_id is not customers.csv's id)
- `tickets.csv` - 600 support tickets, each with its text and one of six categories
- `help_center.json` with `golden_set.json` - 18 help-centre policy documents, and 16 test questions with the document that answers each
- `anomaly_truth.csv` - the order_ids of the 120 planted anomalous orders (very large baskets)