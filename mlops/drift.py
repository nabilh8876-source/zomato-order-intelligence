"""Part E Task 5: drift checks against the training data, with the KS test and PSI.

Run from the repo root: PYTHONPATH=. python mlops/drift.py
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.utils import write_block

REPORT = "reports/partE_serving_and_responsible_ai.md"
SEED = 42
NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL_FEATURES = {"prep_time_min", "rider_load"}      # excluded by the leakage register, still monitored
WEATHER = ["clear", "rain", "heavy_rain", "missing"]

reference = pd.read_csv("data/train.csv")
current = pd.read_csv("data/test.csv")

# The shifted copy: +4 km on every distance, and extra heavy rain until it is 25% of rows
shifted = current.copy()
shifted["distance_km"] = shifted["distance_km"] + 4
heavy_before = int((shifted["weather"] == "heavy_rain").sum())
target = round(0.25 * len(shifted))
others = shifted[shifted["weather"] != "heavy_rain"]                 # every other value, missing included
relabel = others.sample(target - heavy_before, random_state=SEED).index
shifted.loc[relabel, "weather"] = "heavy_rain"
heavy_after = int((shifted["weather"] == "heavy_rain").sum())
print(f"Shifted copy: heavy_rain {heavy_before} -> {heavy_after} of {len(shifted)} rows ({len(relabel)} relabelled)")


def psi_numeric(expected, actual):
    """PSI over 10 bins at the reference quantiles; duplicate edges dropped, outer edges open."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    if len(edges) < 2:
        edges = np.array([-np.inf, np.inf])
    e_share = np.histogram(expected, bins=edges)[0] / len(expected)
    a_share = np.histogram(actual, bins=edges)[0] / len(actual)
    e_share, a_share = np.where(e_share == 0, 1e-4, e_share), np.where(a_share == 0, 1e-4, a_share)
    return float(np.sum((a_share - e_share) * np.log(a_share / e_share))), len(edges) - 1


def psi_weather(expected, actual):
    e = expected.fillna("missing").value_counts(normalize=True).reindex(WEATHER, fill_value=0).to_numpy()
    a = actual.fillna("missing").value_counts(normalize=True).reindex(WEATHER, fill_value=0).to_numpy()
    e, a = np.where(e == 0, 1e-4, e), np.where(a == 0, 1e-4, a)
    return float(np.sum((a - e) * np.log(a / e)))


def flag(psi):
    return "significant" if psi > 0.2 else "monitor" if psi >= 0.1 else "no drift"


def drift_table(other):
    rows = []
    for column in NUMERIC:
        ref, cur = reference[column].dropna(), other[column].dropna()
        ks = ks_2samp(ref, cur)
        psi, bins = psi_numeric(ref.to_numpy(), cur.to_numpy())
        rows.append({"feature": column, "ks_statistic": round(ks.statistic, 4), "ks_p_value": round(ks.pvalue, 4),
                     "psi": round(psi, 4), "bins_used": bins, "flag": flag(psi),
                     "note": "not a model feature" if column in NOT_MODEL_FEATURES else ""})
    weather_psi = psi_weather(reference["weather"], other["weather"])
    rows.append({"feature": "weather", "ks_statistic": None, "ks_p_value": None, "psi": round(weather_psi, 4),
                 "bins_used": 4, "flag": flag(weather_psi), "note": "categories: clear, rain, heavy_rain, missing"})
    return pd.DataFrame(rows)


real = drift_table(current)
moved = drift_table(shifted)
missing_ref = int(reference["weather"].isna().sum())
missing_cur = int(current["weather"].isna().sum())
print("Test set vs training:")
print(real.to_string(index=False))
print("Shifted copy vs training:")
print(moved.to_string(index=False))
write_block(REPORT, "task5_drift", "\n".join([
    f"- Reference: data/train.csv ({len(reference)} rows; weather missing in {missing_ref}). "
    f"Test: {len(current)} rows (weather missing in {missing_cur}).",
    f"- Shifted copy: distance_km + 4, heavy_rain {heavy_before} -> {heavy_after} of {len(shifted)} rows "
    f"({len(relabel)} relabelled, seed {SEED}).",
    "- PSI flags: below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant.",
    "",
    "Test set vs training:",
    "",
    real.to_markdown(index=False),
    "",
    "Shifted copy vs training:",
    "",
    moved.to_markdown(index=False),
]))
print("Wrote", REPORT)
