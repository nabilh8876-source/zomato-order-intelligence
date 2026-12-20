

<!-- api_checks:start -->
## API checks (tests/api_checks.py)

```
GET / -> 200
GET /health -> 200
GET /info -> 200
GET /metrics -> 200
POST /predict/eta -> 200 {'eta_minutes': 51.702165486008845, 'model_version': 'eta-0c0587472d1f'}
POST /predict/cancel-risk -> 200 {'cancel_probability': 0.12607659056041975, 'flag': False, 'threshold': 0.55, 'model_version': 'cancel-3a8db81b736d'}
POST /support/ask -> 200, answered from ['ZPOL-PY-01']
POST /predict/eta with items = 0 -> 422
5 complete test rows: largest API vs offline gap - ETA 7.105427357601002e-15, cancel probability 2.7755575615628914e-17
POST /support/ask with an injection attempt -> refused: True
All API checks passed.
```
<!-- api_checks:end -->


<!-- traffic:start -->
## 200 simulated requests (scripts/partE_traffic.py)

- Predictions: 200, errors: 0, share of the last 100 cancel-risk predictions flagged: 0.17

| percentile | latency (ms) |
|---|---|
| P50 | 23.688 |
| P95 | 66.589 |
| P99 | 77.898 |

20 sample lines from logs/predictions.jsonl (the log file itself is not committed):

```
{"timestamp": "2026-12-19T17:02:30.325+00:00", "model_version": "eta-0c0587472d1f", "endpoint": "/predict/eta", "prediction": 47.6762, "confidence": 0.8719, "latency_ms": 19.477}
{"timestamp": "2026-12-19T17:02:30.410+00:00", "model_version": "cancel-3a8db81b736d", "endpoint": "/predict/cancel-risk", "prediction": 0.263591, "confidence": 0.736409, "latency_ms": 77.879}
{"timestamp": "2026-12-19T17:02:30.435+00:00", "model_version": "eta-0c0587472d1f", "endpoint": "/predict/eta", "prediction": 51.5635, "confidence": 0.8816, "latency_ms": 17.788}
{"timestamp": "2026-12-19T17:02:30.506+00:00", "model_version": "cancel-3a8db81b736d", "endpoint": "/predict/cancel-risk", "prediction": 0.196321, "confidence": 0.803679, "latency_ms": 66.552}
{"timestamp": "2026-12-19T17:02:30.516+00:00", "model_version": "eta-0c0587472d1f", "endpoint": "/predict/eta", "prediction": 50.4692, "confidence": 0.879, "latency_ms": 7.031}
{"timestamp": "2026-12-19T17:02:30.563+00:00", "model_version": "cancel-3a8db81b736d", "endpoint": "/predict/cancel-risk", "prediction": 0.13238, "confidence": 0.86762, "latency_ms": 44.225}
{"timestamp": "2026-12-19T17:02:30.571+00:00", "model_version": "eta-0c0587472d1f", "endpoint": "/predict/eta", "prediction": 48.4119, "confidence": 0.8739, "latency_ms": 6.041}
{"timestamp": "2026-12-19T17:02:30.614+00:00", "model_version": "cancel-3a8db81b736d", "endpoint": "/predict/cancel-risk", "prediction": 0.158869, "confidence": 0.841131, "latency_ms": 40.745}
{"timestamp": "2026-12-19T17:02:30.624+00:00", "model_version": "eta-0c0587472d1f", "endpoint": "/predict/eta", "prediction": 93.309, "confidence": 0.9346, "latency_ms": 6.2}
{"timestamp": "2026-12-19T17:02:30.671+00:00", "model_version": "cancel-3a8db81b736d", "endpoint": "/predict/cancel-risk", "prediction": 0.596422, "confidence": 0.596422, "latency_ms": 45.241}
{"timestamp": "2026-12-19T17:02:30.681+00:00", "model_version": "eta-0c0587472d1f", "endpoint": "/predict/eta", "prediction": 69.6356, "confidence": 0.9123, "latency_ms": 6.704}
{"timestamp": "2026-12-19T17:02:30.728+00:00", "model_version": "cancel-3a8db81b736d", "endpoint": "/predict/cancel-risk", "prediction": 0.360228, "confidence": 0.639772, "latency_ms": 44.49}
{"timestamp": "2026-12-19T17:02:30.738+00:00", "model_version": "eta-0c0587472d1f", "endpoint": "/predict/eta", "prediction": 34.1415, "confidence": 0.8212, "latency_ms": 5.809}
{"timestamp": "2026-12-19T17:02:30.772+00:00", "model_version": "cancel-3a8db81b736d", "endpoint": "/predict/cancel-risk", "prediction": 0.15888, "confidence": 0.84112, "latency_ms": 33.12}
{"timestamp": "2026-12-19T17:02:30.784+00:00", "model_version": "eta-0c0587472d1f", "endpoint": "/predict/eta", "prediction": 49.2715, "confidence": 0.8761, "latency_ms": 7.851}
{"timestamp": "2026-12-19T17:02:30.810+00:00", "model_version": "cancel-3a8db81b736d", "endpoint": "/predict/cancel-risk", "prediction": 0.189288, "confidence": 0.810712, "latency_ms": 23.709}
{"timestamp": "2026-12-19T17:02:30.820+00:00", "model_version": "eta-0c0587472d1f", "endpoint": "/predict/eta", "prediction": 54.5762, "confidence": 0.8881, "latency_ms": 6.656}
{"timestamp": "2026-12-19T17:02:30.857+00:00", "model_version": "cancel-3a8db81b736d", "endpoint": "/predict/cancel-risk", "prediction": 0.382666, "confidence": 0.617334, "latency_ms": 34.948}
{"timestamp": "2026-12-19T17:02:30.865+00:00", "model_version": "eta-0c0587472d1f", "endpoint": "/predict/eta", "prediction": 70.1111, "confidence": 0.9129, "latency_ms": 6.049}
{"timestamp": "2026-12-19T17:02:30.904+00:00", "model_version": "cancel-3a8db81b736d", "endpoint": "/predict/cancel-risk", "prediction": 0.668802, "confidence": 0.668802, "latency_ms": 36.93}
```
<!-- traffic:end -->

Why P99 matters: the average hides slow outliers; P99 shows how long the slowest 1 percent of requests take, and at our volume that is still many customers waiting at checkout, so it is the number to keep low.



<!-- gates_pass:start -->
## Release gates on `data\train.csv` (passing run)

| gate   | status   | detail                                                                                                                                                             |
|:-------|:---------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| data   | PASS     | no missing values after the pipeline's imputation; 34 features (expected 34); cancelled is binary [0, 1]; no constant feature; minority share 0.065 (minimum 0.05) |
| model  | PASS     | ETA test RMSE 6.105 vs baseline 14.750 (58.6% lower; at least 30% required); cancel-risk PR-AUC 0.245 vs 2 x positive rate 0.131; no NaN probabilities             |
| output | PASS     | cancel labels are only [0, 1]; every ETA is positive (smallest 23.46 min)                                                                                          |

Exit code: 0
<!-- gates_pass:end -->


<!-- gates_fail:start -->
## Release gates on `data\train_constant_tmp.csv` (failing run)

| gate   | status   | detail                                                                                                                                                 |
|:-------|:---------|:-------------------------------------------------------------------------------------------------------------------------------------------------------|
| data   | FAIL     | constant feature(s): ['items']                                                                                                                         |
| model  | PASS     | ETA test RMSE 6.105 vs baseline 14.750 (58.6% lower; at least 30% required); cancel-risk PR-AUC 0.245 vs 2 x positive rate 0.131; no NaN probabilities |
| output | PASS     | cancel labels are only [0, 1]; every ETA is positive (smallest 23.46 min)                                                                              |

Exit code: 1
<!-- gates_fail:end -->

Why the 5 percent minimum: if fewer than 5 percent of the training rows are cancellations, the model has too few positive examples to learn from and a 'never cancelled' model looks good, so the gate stops the release. It is configurable (`--min-minority`) because a naturally balanced target would need a different rule.



<!-- uvicorn_health:start -->
## Container and Uvicorn run

Docker could not be installed on this machine, so the image build could not be executed. The `Dockerfile` is committed and the same API was run locally with Uvicorn:

```
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
INFO:     Started server process [17904]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     127.0.0.1:64874 - "GET /health HTTP/1.1" 200 OK
```

Calling `/health` on that server:

```
status 200
{
  "status": "ok"
}
```
<!-- uvicorn_health:end -->
