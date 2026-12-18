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
    """Apply the cleaning steps in order. Return the cleaned table and the log (a list of rows)."""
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

    # Cleaning step 3: fix the types
    # 3a. Prices: remove "INR", commas and spaces, then turn the text into a number
    price = df["order_value_inr"].str.replace("INR", "")
    price = price.str.replace(",", "")
    price = price.str.strip()
    df["order_value_inr"] = price.astype(float)

    # 3b. Dates: two styles, so read each style with its exact format
    dash_dates = pd.to_datetime(df["order_ts"], format="%Y-%m-%d %H:%M", errors="coerce")
    slash_dates = pd.to_datetime(df["order_ts"], format="%d/%m/%Y %H:%M", errors="coerce")
    df["order_ts"] = dash_dates.fillna(slash_dates)
    log_state(df, "3. fix types", log)

    # Cleaning step 4: remove impossible rows (0 items or a negative distance)
    zero_items = df["items"] == 0
    negative_distance = df["distance_km"] < 0
    df = df[~(zero_items | negative_distance)].reset_index(drop=True)
    log_state(df, "4. remove impossible rows", log)

    return df, log

def flag_outliers(train, test):
    """Mark unusual order values, using IQR fences learned from the training set only."""
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    low_fence = q1 - 1.5 * iqr
    high_fence = q3 + 1.5 * iqr

    # 1 = outside the fences, 0 = inside. Every row stays; we only mark it.
    train_value = train["order_value_inr"]
    test_value = test["order_value_inr"]
    train["is_value_outlier"] = ((train_value < low_fence) | (train_value > high_fence)).astype(int)
    test["is_value_outlier"] = ((test_value < low_fence) | (test_value > high_fence)).astype(int)

    return train, test, low_fence, high_fence

def impute_train_test(train, test):
    """Fill the blanks with values learned from the training set only."""
    fill_values = {
        "distance_km": float(train["distance_km"].median()),
        "prep_time_min": float(train["prep_time_min"].median()),
        "rider_load": float(train["rider_load"].median()),
        "weather": train["weather"].mode()[0],
    }
    train = train.fillna(fill_values)
    test = test.fillna(fill_values)

    # The brief asks for a check that nothing is missing any more
    assert train.isna().sum().sum() == 0, "train still has missing values"
    assert test.isna().sum().sum() == 0, "test still has missing values"

    return train, test, fill_values