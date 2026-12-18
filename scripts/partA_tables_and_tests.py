"""Part A, tasks 5-8: merged tables, a NumPy check, exploratory tables and hypothesis tests.

Run from the repo root after partA_clean_and_audit.py:
PYTHONPATH=. python scripts/partA_tables_and_tests.py
"""
import pandas as pd

from src.utils import write_block

REPORT = "reports/partA_data_audit.md"

train = pd.read_csv("data/train_imputed.csv")
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")

# Task 5: join each order to its restaurant, then to its customer (left joins keep every order).
# indicator= adds a column saying whether the order found a match ("both") or not ("left_only").
# suffixes= keeps our own column names and renames any clashing column from the other table.
merged = train.merge(restaurants, on="restaurant_id", how="left",
                     indicator="_merge_restaurant", suffixes=("", "_rest"))
merged = merged.merge(customers, on="customer_id", how="left",
                      indicator="_merge_customer", suffixes=("", "_cust"))

assert len(merged) == len(train), "the joins added or lost rows"
assert (merged["_merge_restaurant"] == "left_only").sum() == 0, "an order has no restaurant"
assert (merged["_merge_customer"] == "left_only").sum() == 0, "an order has no customer"
print("Joins OK: every order found its restaurant and its customer. Rows:", len(merged))

# (a) Mean delivery time, order count and cancellation rate for each city and weather (15 rows)
by_city_weather = (
    merged.groupby(["city", "weather"])
    .agg(
        mean_delivery_min=("delivery_time_min", "mean"),
        orders=("order_id", "count"),
        cancel_rate=("cancelled", "mean"),
    )
    .reset_index()
)
print(by_city_weather.round(4).to_string(index=False))

# (b) Percentage of each city's orders that took more than 60 minutes
merged["over_60_min"] = merged["delivery_time_min"] > 60
pct_over_60 = (merged.groupby("city")["over_60_min"].mean() * 100).reset_index(name="pct_over_60_min")
print(pct_over_60.round(2).to_string(index=False))

write_block(REPORT, "task5_city_weather", by_city_weather.round(4).to_markdown(index=False))
write_block(REPORT, "task5_over_60", pct_over_60.round(2).to_markdown(index=False))
print("Wrote the Task 5 tables to", REPORT)