# Decision records and risk register

## Decision 1: lasso as the served ETA model
- Context: twelve ETA runs were compared on the same 5 folds (`experiments/experiment_log.csv`). The unlimited random forest is too large to save and the operational variant uses prep_time_min and rider_load, which are unknown when the estimate is shown.
- Decision: serve the shippable run with the lowest mean CV RMSE, the lasso pipeline.
- Consequence: test RMSE 6.105 min against a 14.750 min baseline, a 4 KB model file and readable coefficients; it cannot capture interactions that the engineered features do not already contain.

## Decision 2: balanced random forest at threshold 0.55 for cancellation risk
- Context: about 6.5 percent of orders are cancelled, so accuracy is misleading. A missed cancellation costs INR 120 and a needless flag INR 15.
- Decision: choose the approach with the highest mean PR-AUC on stratified folds (balanced random forest) and the threshold with the lowest cost on training out-of-fold probabilities (0.55, ties to the lower threshold). The PyTorch network was tested as a challenger and not adopted.
- Consequence: 5,994.98 INR per 1,000 test orders instead of 7,876.25 for flagging nobody. Precision stays low (about 0.2), so most flagged orders are not cancelled and the action on a flag must be cheap.

## Decision 3: free-path support assistant (stub model, TF-IDF retrieval, refusal threshold 0.30)
- Context: no paid API, the embedding and cross-encoder downloads are blocked, and no key may be committed.
- Decision: a deterministic stub language model, TF-IDF vectors as the dense retriever (best MRR 0.698), and a refusal when the best similarity is below 0.30 (highest combined in-scope and out-of-scope rate).
- Consequence: answers are exact policy text, so nothing is invented, but paraphrased questions are often refused or matched to the wrong policy.

## Decision 4: Uvicorn instead of a container run
- Context: Docker could not be installed on my machine.
- Decision: commit the Dockerfile and run the same API with Uvicorn; record the /health call in `docs/verification_log.md`.
- Consequence: the image build is unverified; the Dockerfile is graded by reading it.

## Risk register
| risk | likelihood | impact | mitigation |
|---|---|---|---|
| Weather or distance mix shifts (heavy-rain season) and ETA errors grow | medium | high | weekly PSI check in `mlops/drift.py`; retrain when PSI is above 0.2 |
| Cancel-risk flags fall unevenly across cities (selection ratio 0.748, below 0.80) | measured | medium | review per-city thresholds and monitor the ratio each release |
| Assistant gives a wrong policy for a paraphrased question | medium | medium | refusal threshold, human support route, judge and human grading |
| Prompt injection or personal data in answers | low | high | input guard (two levels) and output masking of emails, cards and phone numbers |
| A broken data batch reaches training | low | high | data, model and output release gates that exit non-zero |
