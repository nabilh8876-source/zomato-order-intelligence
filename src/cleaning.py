"""Cleaning functions for Part A (orders.csv)."""
import pandas as pd

# The brief counts missing cells across these four columns
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]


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

    return df, pd.DataFrame(log)