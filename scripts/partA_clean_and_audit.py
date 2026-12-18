"""Part A runner. Run from the repo root: PYTHONPATH=. python scripts/partA_clean_and_audit.py"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import clean_orders, flag_outliers, impute_train_test, log_state
from src.utils import write_block
# Load exactly as the brief says: keep the text "NA", but treat empty cells as missing
raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

clean, log = clean_orders(raw)

# Task 3: safety checks. If a rule is broken, the script stops here and shows the message.
CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
FIRST_TIME = pd.Timestamp("2026-01-01 00:00")
LAST_TIME = pd.Timestamp("2026-04-30 23:59")

assert clean.duplicated().sum() == 0, "duplicate rows found"
assert set(clean["city"].unique()) == CITIES, "city names are not exactly the five cities"
assert clean["items"].min() >= 1, "an order has fewer than 1 item"
assert clean["distance_km"].min() > 0, "a distance is 0 or below"
assert clean["order_ts"].isna().sum() == 0, "a date could not be read"
assert clean["order_ts"].min() >= FIRST_TIME, "a date is before 1 Jan 2026"
assert clean["order_ts"].max() <= LAST_TIME, "a date is after 30 Apr 2026"
assert clean["order_value_inr"].dtype == "float64", "order_value_inr is not a number type"

print("All checks passed. Cleaned rows:", len(clean))

# Task 4a: split into train (80%) and test (20%), with the same cancel rate in both
train, test = train_test_split(clean, test_size=0.2, random_state=42, stratify=clean["cancelled"])
print("Train rows:", len(train), "| Test rows:", len(test))
print("Cancel rate - train:", round(train["cancelled"].mean(), 4), "| test:", round(test["cancelled"].mean(), 4))

# Task 4b: mark unusual order values, with fences from the training set only
train, test, low_fence, high_fence = flag_outliers(train, test)
print("Outlier fences (INR):", round(low_fence, 2), "to", round(high_fence, 2))
print("Outliers - train:", train["is_value_outlier"].sum(), "| test:", test["is_value_outlier"].sum())
log_state(pd.concat([train, test]), "5. flag value outliers", log)

# Task 4c: save both sets now, with the flag and with their missing values still in place
train.to_csv("data/train.csv", index=False, lineterminator="\n")
test.to_csv("data/test.csv", index=False, lineterminator="\n")
print("Saved data/train.csv and data/test.csv")

# Task 4d: fill the blanks with values from the training set, then save the filled copies
train_imputed, test_imputed, fill_values = impute_train_test(train, test)
print("Fill values:", fill_values)
log_state(pd.concat([train_imputed, test_imputed]), "6. fill missing values", log)
train_imputed.to_csv("data/train_imputed.csv", index=False, lineterminator="\n")
test_imputed.to_csv("data/test_imputed.csv", index=False, lineterminator="\n")
print("Saved data/train_imputed.csv and data/test_imputed.csv")

# The full audit log, from the raw file to the filled training and test sets
print(pd.DataFrame(log).to_string(index=False))


# Task 4e: write the audit log and the Task 4 numbers into the report, between markers
REPORT = "reports/partA_data_audit.md"
write_block(REPORT, "cleaning_log", pd.DataFrame(log).to_markdown(index=False))

task4_lines = [
    f"- Train rows: {len(train)} | Test rows: {len(test)}",
    f"- Cancel rate: train {round(train['cancelled'].mean(), 4)}, test {round(test['cancelled'].mean(), 4)}",
    f"- Outlier fences from the training set (INR): {round(low_fence, 1)} to {round(high_fence, 1)}",
    f"- Orders flagged as value outliers: {train['is_value_outlier'].sum()} in train, {test['is_value_outlier'].sum()} in test",
    f"- Fill values from the training set: {fill_values}",
]
write_block(REPORT, "task4_numbers", "\n".join(task4_lines))
print("Wrote", REPORT)