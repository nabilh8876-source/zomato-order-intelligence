"""Feature building for Part B. Training, the API and the release gates all import from here."""
from functools import lru_cache

import numpy as np
import pandas as pd

# The raw order columns a model may use. Everything else in orders.csv is left out on purpose
# (see the leakage register in reports/partB_eta_model.md).
INPUT_COLUMNS = [
    "restaurant_id", "order_ts", "city", "items", "order_value_inr",
    "distance_km", "weather", "payment_mode", "promo_used",
]

# Known only after the order is placed and cooked, so the main model leaves them out.
# One feature-set variant adds them back to show what they are worth.
OPERATIONAL_COLUMNS = ["prep_time_min", "rider_load"]

# The columns build_features hands to the model, split by type
NUMERIC_FEATURES = [
    "items", "order_value_inr", "distance_km", "promo_used",
    "rating", "avg_prep_min", "price_tier",
    "hour_sin", "hour_cos", "is_peak", "restaurant_order_count", "distance_x_heavy_rain",
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]

# A plainer variant without the engineered columns, used as a feature-set comparison
RAW_NUMERIC_FEATURES = ["items", "order_value_inr", "distance_km", "promo_used",
                        "rating", "avg_prep_min", "price_tier"]
RAW_CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine"]


@lru_cache(maxsize=1)
def load_restaurants():
    """Read restaurants.csv once; later calls reuse the same table."""
    return pd.read_csv("data/restaurants.csv")


def build_features(df, freq_counts):
    """Turn raw order rows into model features. Works on one row or many."""
    keep = [c for c in INPUT_COLUMNS + OPERATIONAL_COLUMNS if c in df.columns]
    out = df[keep].merge(load_restaurants(), on="restaurant_id", how="left")

    # Time of day: a peak flag for 19:00-21:59, and the hour on a circle so 23:00 sits next to 00:00
    hour = pd.to_datetime(out["order_ts"], format="ISO8601").dt.hour
    out["is_peak"] = hour.between(19, 21).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # How many training orders each restaurant had (0 for a restaurant never seen in training)
    out["restaurant_order_count"] = out["restaurant_id"].map(freq_counts).fillna(0)

    # Interaction: long trips in heavy rain take extra time
    out["distance_x_heavy_rain"] = out["distance_km"] * (out["weather"] == "heavy_rain")

    # Binned distance, with its own label when the distance is missing
    band = pd.cut(out["distance_km"], bins=[0, 3, 7, np.inf], labels=["0-3 km", "3-7 km", "7+ km"])
    out["distance_band"] = band.cat.add_categories("missing").fillna("missing").astype(str)

    return out