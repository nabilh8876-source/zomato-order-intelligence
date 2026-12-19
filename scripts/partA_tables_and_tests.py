"""Part A, tasks 5-8: merged tables, a NumPy check, exploratory tables and hypothesis tests.

Run from the repo root after partA_clean_and_audit.py:
PYTHONPATH=. python scripts/partA_tables_and_tests.py
"""
import numpy as np
import pandas as pd
from scipy import stats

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

# Task 7a: skewness of delivery time and order value, raw and after log1p
skew_rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    skew_rows.append({
        "column": col,
        "skew_raw": round(train[col].skew(), 3),
        "skew_after_log1p": round(np.log1p(train[col]).skew(), 3),
    })
skew_table = pd.DataFrame(skew_rows)
print(skew_table.to_string(index=False))

# Task 7b: the three numeric features most correlated with delivery time
not_features = ["order_id", "restaurant_id", "customer_id", "delivery_time_min",
                "cancelled", "refund_issued", "is_value_outlier"]
numeric = train.select_dtypes("number").drop(columns=not_features, errors="ignore")
corr = numeric.corrwith(train["delivery_time_min"])
top3 = corr.abs().sort_values(ascending=False).head(3).index
top3_table = pd.DataFrame({"feature": top3, "correlation": corr[top3].round(3).to_numpy()})
print(top3_table.to_string(index=False))

# Task 7c: data-quality table, counted on the raw file
raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
FIVE_CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
raw_ts_text = raw["order_ts"].str.strip()
raw_ts = pd.to_datetime(raw_ts_text, format="%Y-%m-%d %H:%M", errors="coerce").fillna(
    pd.to_datetime(raw_ts_text, format="%d/%m/%Y %H:%M", errors="coerce"))

duplicate = raw.duplicated()
zero_items = raw["items"] == 0
negative_distance = raw["distance_km"] < 0
missing = raw[["distance_km", "prep_time_min", "rider_load"]].isna().any(axis=1) | (raw["weather"].str.strip() == "NA")
bad_city = ~raw["city"].isin(FIVE_CITIES)
price_text = raw["order_value_inr"].str.contains("INR") | raw["order_value_inr"].str.contains(",")
slash_date = raw["order_ts"].str.contains("/")
out_of_window = raw_ts.isna() | (raw_ts < pd.Timestamp("2026-01-01 00:00")) | (raw_ts > pd.Timestamp("2026-04-30 23:59"))

quality_table = pd.DataFrame([
    {"dimension": "accuracy",
     "defect": f"{duplicate.sum()} exact duplicate rows, {zero_items.sum()} orders with 0 items, {negative_distance.sum()} negative distances",
     "affected_rows": int((duplicate | zero_items | negative_distance).sum()),
     "fixed_by": "step 1 (duplicates), step 4 (impossible values)"},
    {"dimension": "completeness",
     "defect": "missing distance, prep time, rider load or weather (including the text NA)",
     "affected_rows": int(missing.sum()),
     "fixed_by": "step 2 (NA text to a real blank), task 4 (filled with training medians and mode)"},
    {"dimension": "consistency",
     "defect": f"{bad_city.sum()} city values not one of the five exact names, {price_text.sum()} prices written as text, {slash_date.sum()} day-first dates",
     "affected_rows": int((bad_city | price_text | slash_date).sum()),
     "fixed_by": "step 2 (city names), step 3 (prices and dates)"},
    {"dimension": "timeliness",
     "defect": "order times unreadable or outside 1 Jan to 30 Apr 2026: none found",
     "affected_rows": int(out_of_window.sum()),
     "fixed_by": "no step needed"},
])
print(quality_table.to_string(index=False))

write_block(REPORT, "task7_skewness", skew_table.to_markdown(index=False))
write_block(REPORT, "task7_correlations", top3_table.to_markdown(index=False))
write_block(REPORT, "task7_quality", quality_table.to_markdown(index=False))

# Task 8: four hypothesis tests on the filled training set, at a significance level of 0.05
ALPHA = 0.05

def decision(p_value):
    return "reject H0" if p_value < ALPHA else "do not reject H0"

# i. Clear vs rain delivery time: 500 orders of each, normality check first
clear = train.loc[train["weather"] == "clear", "delivery_time_min"].sample(500, random_state=42)
rain = train.loc[train["weather"] == "rain", "delivery_time_min"].sample(500, random_state=42)
shapiro_clear = stats.shapiro(clear).pvalue
shapiro_rain = stats.shapiro(rain).pvalue
both_normal = shapiro_clear > ALPHA and shapiro_rain > ALPHA
if both_normal:
    method_i, result_i = "t-test", stats.ttest_ind(clear, rain)
else:
    method_i, result_i = "Mann-Whitney U", stats.mannwhitneyu(clear, rain, alternative="two-sided")
print("Shapiro-Wilk p-values - clear:", shapiro_clear, "| rain:", shapiro_rain)

# ii. Delivery time across the five cities
city_groups = [train.loc[train["city"] == c, "delivery_time_min"] for c in sorted(train["city"].unique())]
if both_normal:
    method_ii, result_ii = "one-way ANOVA", stats.f_oneway(*city_groups)
else:
    method_ii, result_ii = "Kruskal-Wallis", stats.kruskal(*city_groups)

# iii. Payment mode vs cancelled
observed = pd.crosstab(train["payment_mode"], train["cancelled"])
chi2, p_iii, dof, expected_array = stats.chi2_contingency(observed)
expected = pd.DataFrame(expected_array, index=observed.index, columns=observed.columns).round(1)
print("Observed:\n", observed, "\nExpected:\n", expected)

# iv. 95% confidence interval for the mean delivery time
eta_train = train["delivery_time_min"]
mean, sd, n = eta_train.mean(), eta_train.std(), len(eta_train)
margin = 1.96 * sd / np.sqrt(n)
ci_text = f"Mean delivery time {mean:.2f} min, 95% CI {mean - margin:.2f} to {mean + margin:.2f} min (n = {n})"
print(ci_text)

tests_table = pd.DataFrame([
    {"test": "i. clear vs rain delivery time", "H0": "same distribution of delivery time",
     "H1": "different distributions", "method": method_i,
     "statistic": round(float(result_i.statistic), 3), "p_value": float(result_i.pvalue),
     "decision": decision(result_i.pvalue)},
    {"test": "ii. delivery time across 5 cities", "H0": "all five cities have the same delivery time",
     "H1": "at least one city differs", "method": method_ii,
     "statistic": round(float(result_ii.statistic), 3), "p_value": float(result_ii.pvalue),
     "decision": decision(result_ii.pvalue)},
    {"test": "iii. payment mode vs cancelled", "H0": "payment mode and cancellation are independent",
     "H1": "they are associated", "method": "chi-square test of independence",
     "statistic": round(float(chi2), 3), "p_value": float(p_iii),
     "decision": decision(p_iii)},
])
print(tests_table[["test", "method", "statistic", "p_value", "decision"]].to_string(index=False))

write_block(REPORT, "task8_tests", tests_table.to_markdown(index=False))
write_block(REPORT, "task8_observed", observed.to_markdown())
write_block(REPORT, "task8_expected", expected.to_markdown())
write_block(REPORT, "task8_ci", "- " + ci_text)
print("Wrote the Task 7 and 8 tables to", REPORT)