"""Cleaning functions for Part A (orders.csv)."""
import numpy as np
import pandas as pd

# The brief counts missing cells across these four columns
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]

# The columns that hold text in the raw file
TEXT_COLS = ["order_ts", "city", "order_value_inr", "weather", "payment_mode"]


def log_state(df, step, log):
    """Record the row count and missing-cell count at this point."""
    log.append({
        "step": step,
        "rows": len(df),
        "missing_cells": int(df[MISSING_COLS].isna().sum().sum()),
    })


def clean_orders(df):
    """Apply the cleaning steps in order. Return the cleaned table and the log."""
    log = []
    log_state(df, "raw", log)

    # Cleaning step 1: remove exact duplicate rows, keeping the first copy
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    log_state(df, "1. remove duplicates", log)

    # Cleaning step 2: standardise the text
    for col in TEXT_COLS:
        df[col] = df[col].str.strip()
    df["city"] = df["city"].str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})
    df.loc[df["weather"] == "NA", "weather"] = np.nan
    log_state(df, "2. standardise text", log)

    return df, pd.DataFrame(log)