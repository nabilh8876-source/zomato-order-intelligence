"""Part A runner. Run from the repo root: PYTHONPATH=. python scripts/partA_clean_and_audit.py"""
import pandas as pd

from src.cleaning import clean_orders

# Load exactly as the brief says: keep the text "NA", but treat empty cells as missing
raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

clean, log = clean_orders(raw)
print(log.to_string(index=False))
# Temporary checks for step 4 (we'll remove these later)
print((clean["items"] == 0).sum())
print((clean["distance_km"] < 0).sum())
print(clean["distance_km"].isna().sum())