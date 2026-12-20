# Zomato Order Intelligence Platform

Delivery-time (ETA), cancellation-risk and support-assistant system built on synthetic Zomato-style data (Masai School capstone). One repository holds the data generator, the cleaning and audit (Part A), the predictive models (Part B), customer intelligence (Part C), the support assistant (Part D) and the API with release checks and responsible-AI work (Part E).

## Status
- Part A: data cleaning, audit, tables and hypothesis tests - `reports/partA_data_audit.md`
- Part B Stage 1: delivery-time model - `reports/partB_eta_model.md`, `models/eta_pipeline.joblib`, `experiments/experiment_log.csv`
- Part B Stage 2: cancellation-risk classifier - `reports/partB_cancel_risk.md`, `models/cancel_pipeline.joblib`, `models/cancel_threshold.json`
- Part B Stage 3: PyTorch neural-network challenger - `reports/partB_neural_challenger.md`, `models/cancel_mlp.pt`
- Part C: segmentation, anomaly detection, recommendations - `reports/partC_customer_intelligence.md`
- Part D: ticket triage, retrieval, guardrails, evaluation - `reports/partD_support_assistant.md`
- Part E: API, release gates, logging, drift, responsible AI - `reports/partE_serving_and_responsible_ai.md`, `docs/`

## Layout
- `data/` - the generator (`generate_data.py`), the files it writes, the Part A cleaned and split files, `oos_questions.json` (out-of-scope questions) and `human_grades.json` (my grades for Part D)
- `src/` - shared code: `cleaning.py` (Part A), `features.py` (Part B features, used by both saved pipelines), `utils.py` (report helper)
- `scripts/` - one runner per step, listed below
- `app/` - the FastAPI service (`main.py`), the stub language model (`llm.py`), retrieval (`retrieval.py`) and the support assistant (`assistant.py`)
- `guardrails/` - input checks (`input_guard.py`) and output masking (`output_guard.py`)
- `mlops/` - metrics (`monitoring.py`), release gates (`pipeline_gates.py`), drift check (`drift.py`)
- `prompts/` - triage, RAG-answer and judge prompt templates
- `tests/api_checks.py` - API checks against the offline pipelines
- `reports/` - write-ups; tables between `<!-- name:start -->` and `<!-- name:end -->` markers are refreshed by the scripts
- `docs/` - model cards, decision records and risk register, verification log
- `experiments/experiment_log.csv` - every ETA model run
- `models/` - saved pipelines, threshold and network weights
- `chroma_store/` (index) and `logs/` (prediction log) are created when the scripts run and are not committed

## Stack (free path)
Python 3.12 on Windows, exact versions pinned in `requirements.txt`: numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0, imbalanced-learn 0.14.2, xgboost 3.4.1, shap 0.54.1, torch 2.16.0+cpu, fastapi 0.168.3, uvicorn 0.58.0, pydantic 2.14.4, httpx2 2.18.1, rank-bm25 0.2.2. No account, API key or GPU is needed.

Free-path choices:
- Language model: a deterministic stub with the same function signatures (`app/llm.py`): keyword rules for triage, the top retrieved policy text returned verbatim as the answer, and a word-overlap scorer as the judge.
- Embedding model: the sentence-embedding download is blocked on my network, so TF-IDF vectors (English stop words removed) with cosine similarity are the dense stand-in; the column is labelled "dense" in the Part D tables.
- Vector store: the index is a joblib file in `chroma_store/` instead of ChromaDB.
- Cross-encoder: none could be downloaded, so the re-ranked row (d) is identical to row (c).
- Docker: not available on my machine. The `Dockerfile` is committed; the same API was run with Uvicorn and the result is in `docs/verification_log.md`.

## How to reproduce
From the repository root. Each line shows the last line the command prints. On Windows PowerShell run `$env:PYTHONPATH="."` once and leave out the `PYTHONPATH=.` prefix.

~~~
pip install -r requirements.txt
python data/generate_data.py                                  # interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
PYTHONPATH=. python scripts/partA_clean_and_audit.py          # Wrote reports/partA_data_audit.md
PYTHONPATH=. python scripts/partA_tables_and_tests.py         # Wrote the Task 7 and 8 tables to reports/partA_data_audit.md
PYTHONPATH=. python scripts/partB_eta.py                      # Wrote reports/partB_eta_model.md and experiments/experiment_log.csv
PYTHONPATH=. python scripts/partB_cancel.py                   # Wrote reports/partB_cancel_risk.md
PYTHONPATH=. python scripts/partB_neural.py                   # Wrote reports/partB_neural_challenger.md
PYTHONPATH=. python scripts/partC_customer_intelligence.py    # Wrote reports/partC_customer_intelligence.md
PYTHONPATH=. python scripts/partD_build_index.py              # Wrote reports/partD_support_assistant.md
PYTHONPATH=. python scripts/partD_support.py                  # Wrote reports/partD_support_assistant.md
PYTHONPATH=. python tests/api_checks.py                       # All API checks passed.
PYTHONPATH=. python scripts/partE_traffic.py                  # Wrote docs/verification_log.md
PYTHONPATH=. python mlops/pipeline_gates.py data/train.csv    # Exit code: 0
PYTHONPATH=. python mlops/drift.py                            # Wrote reports/partE_serving_and_responsible_ai.md
PYTHONPATH=. python scripts/partE_responsible_ai.py           # Wrote reports/partE_serving_and_responsible_ai.md and the metric blocks of docs/model_card_eta.md and docs/model_card_cancel_risk.md
PYTHONPATH=. python scripts/partE_uvicorn_check.py            # Wrote docs/verification_log.md
~~~

`partB_eta.py` takes about 3 to 4 minutes; the rest take seconds to about a minute.

Key results: 11,960 cleaned orders (train 9,568 / test 2,392). ETA: lasso, test RMSE 6.105 min against a 14.750 min baseline. Cancellation: balanced random forest at threshold 0.55 costs 5,994.98 INR per 1,000 test orders against 7,876.25 for flagging nobody; the PyTorch network does not beat it. Customers: 3 segments; the isolation forest finds 117 of the 120 planted anomalies. Support: dense (TF-IDF) retrieval MRR 0.698, refusal threshold 0.30. API: 200 requests, P50 23.7 ms, P95 66.6 ms, P99 77.9 ms on my laptop.

## How a new engineer would run the API
1. `pip install -r requirements.txt`
2. Run the steps above at least up to `partD_build_index.py` (the models are committed; the retrieval index is built locally).
3. Start the server: `PYTHONPATH=. python -m uvicorn app.main:app --host 0.0.0.0 --port 8000`
4. Call it on port 8000: `GET /health`, `GET /info`, `GET /metrics`, `POST /predict/eta` and `POST /predict/cancel-risk` (one order with the input columns `restaurant_id, order_ts, city, items, order_value_inr, distance_km, weather, payment_mode, promo_used`), `POST /support/ask` with `{"question": "..."}`. The interactive docs are at `/docs`.
5. With Docker: `docker build -t zomato-api .` then `docker run -p 8000:8000 zomato-api`.

Every prediction is logged as one JSON line in `logs/predictions.jsonl` (no request body or personal data).

## Reproducibility notes
- Seed 42 everywhere; all paths are relative to the repository root.
- Re-running on the same operating system gives the same numbers. Between Windows and Linux, only the XGBoost results (the XGBoost rows of the ETA experiment log and Task 5 importance table, the XGBoost row and SHAP tables of the cancellation report) differ slightly even with the same seed and versions; the chosen models (lasso and the balanced random forest) and every other number are identical.
- Latency numbers depend on the machine.
- `requirements.txt` adds the PyTorch CPU package index on its first line, so torch installs as the small CPU build on every system.

## Data dictionary: orders.csv (16 columns)
| column | meaning |
|---|---|
| order_id | unique order number |
| customer_id | the customer who placed the order (links to customers.csv) |
| restaurant_id | the restaurant that prepared the order (links to restaurants.csv) |
| order_ts | date and time the order was placed (Jan-Apr 2026) |
| city | city of the order: Bengaluru, Mumbai, Delhi, Hyderabad or Pune |
| items | number of items in the basket |
| order_value_inr | basket value in rupees |
| distance_km | delivery distance in km |
| prep_time_min | actual kitchen preparation time in minutes |
| rider_load | number of orders the rider was carrying |
| weather | clear, rain or heavy_rain |
| payment_mode | upi, card, cod (cash on delivery) or wallet |
| promo_used | 1 if a promo code was used, otherwise 0 |
| delivery_time_min | minutes from order to delivery (the ETA target) |
| cancelled | 1 if the order was cancelled, otherwise 0 (the cancellation target) |
| refund_issued | 1 if a refund was issued; always 1 for cancelled orders, so it leaks the cancellation |

## Other data files
- `restaurants.csv` - 240 restaurants: cuisine, rating, avg_prep_min, price_tier
- `customers.csv` - 1,800 customers: home city, monthly_orders, avg_order_value_inr, promo_share, late_night_share
- `interactions.csv` - a separate ratings panel: 3,000 users x 80 restaurants, about 92% empty (user_id is not customers.csv's id)
- `tickets.csv` - 600 support tickets, each with its text and one of six categories
- `help_center.json` with `golden_set.json` - 18 help-centre policy documents, and 16 test questions with the document that answers each
- `anomaly_truth.csv` - the order_ids of the 120 planted anomalous orders (very large baskets)