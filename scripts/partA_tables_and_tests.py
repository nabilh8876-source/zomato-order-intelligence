"""Part A, tasks 5-8: merged tables, a NumPy check, exploratory tables and hypothesis tests.

Run from the repo root after partA_clean_and_audit.py:
PYTHONPATH=. python scripts/partA_tables_and_tests.py
"""
import numpy as np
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

# Task 6: rebuild the same two tables with NumPy matrix maths (no loops), then check they agree
eta = merged["delivery_time_min"].to_numpy(dtype=float)
city = merged["city"].to_numpy(dtype=str)
weather = merged["weather"].to_numpy(dtype=str)

cities = np.array(sorted(merged["city"].unique()))        # alphabetical, like the pandas tables
weathers = np.array(sorted(merged["weather"].unique()))

# One column per city (and per weather): 1.0 where the order belongs to it, 0.0 elsewhere
C = (city[:, None] == cities[None, :]).astype(float)         # orders x 5
W = (weather[:, None] == weathers[None, :]).astype(float)    # orders x 3

numpy_means = (C.T @ (W * eta[:, None])) / (C.T @ W)                     # 5 x 3 mean delivery times
numpy_pct = (C * (eta > 60)[:, None]).sum(axis=0) / C.sum(axis=0) * 100  # 5 percentages over 60 min

# The same numbers from the pandas tables, put in the same order
pandas_means = by_city_weather.pivot(index="city", columns="weather", values="mean_delivery_min")
pandas_means = pandas_means.loc[cities, weathers].to_numpy()
pandas_pct = pct_over_60.set_index("city").loc[cities, "pct_over_60_min"].to_numpy()

diff_means = np.abs(numpy_means - pandas_means).max()
diff_pct = np.abs(numpy_pct - pandas_pct).max()
assert diff_means < 1e-6 and diff_pct < 1e-6, "NumPy and pandas disagree"
print("NumPy matches pandas. Largest difference - means:", diff_means, "| percentages:", diff_pct)
write_block(REPORT, "task6_numpy_check",
            f"- Largest absolute difference between NumPy and pandas: means {diff_means}, percentages {diff_pct}")