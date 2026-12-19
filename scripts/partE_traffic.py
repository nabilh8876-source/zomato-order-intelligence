"""Part E Task 4: send 200 simulated requests through the API and record latency and sample logs.

Run from the repo root: PYTHONPATH=. python scripts/partE_traffic.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import LOG_PATH, app
from mlops.monitoring import MONITOR
from src.features import INPUT_COLUMNS
from src.utils import write_block

if LOG_PATH.exists():
    LOG_PATH.unlink()                    # start a fresh log for this run

test = pd.read_csv("data/test.csv").sample(100, random_state=42)
rows = []
for _, row in test.iterrows():
    body = {c: (None if pd.isna(row[c]) else row[c].item() if hasattr(row[c], "item") else row[c]) for c in INPUT_COLUMNS}
    rows.append(body)

with TestClient(app) as client:
    for body in rows:                    # 100 orders x 2 endpoints = 200 requests
        assert client.post("/predict/eta", json=body).status_code == 200
        assert client.post("/predict/cancel-risk", json=body).status_code == 200
    snapshot = client.get("/metrics").json()

latency = snapshot["latency_ms"]
log_lines = Path(LOG_PATH).read_text(encoding="utf-8").splitlines()
print(f"Requests: {snapshot['total_predictions']}, errors: {snapshot['errors']}, "
      f"flagged share of the last 100 cancel-risk calls: {snapshot['flagged_share_last_100']}")
print(f"Latency ms - P50 {latency['p50']}, P95 {latency['p95']}, P99 {latency['p99']}")
write_block("docs/verification_log.md", "traffic", "\n".join([
    "## 200 simulated requests (scripts/partE_traffic.py)",
    "",
    f"- Predictions: {snapshot['total_predictions']}, errors: {snapshot['errors']}, "
    f"share of the last 100 cancel-risk predictions flagged: {snapshot['flagged_share_last_100']}",
    "",
    "| percentile | latency (ms) |",
    "|---|---|",
    f"| P50 | {latency['p50']} |",
    f"| P95 | {latency['p95']} |",
    f"| P99 | {latency['p99']} |",
    "",
    "20 sample lines from logs/predictions.jsonl (the log file itself is not committed):",
    "",
    "```",
    *log_lines[:20],
    "```",
]))
print("Wrote docs/verification_log.md")
