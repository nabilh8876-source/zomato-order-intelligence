"""Part B Stage 1: delivery-time (ETA) regression.

Run from the repo root after both Part A scripts:
PYTHONPATH=. python scripts/partB_eta.py
"""
import hashlib
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, OPERATIONAL_COLUMNS,
                          RAW_CATEGORICAL_FEATURES, RAW_NUMERIC_FEATURES, build_features)
from src.utils import write_block

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPORT = "reports/partB_eta_model.md"
LOG_PATH = "experiments/experiment_log.csv"
MODEL_PATH = "models/eta_pipeline.joblib"
TARGET = "delivery_time_min"
SEED = 42

os.makedirs("experiments", exist_ok=True)
os.makedirs("models", exist_ok=True)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y = train[TARGET]
y_test = test[TARGET]
with open("data/train.csv", "rb") as f:
    data_version = hashlib.sha256(f.read()).hexdigest()

# How many training orders each restaurant has. It uses no target, so counting on the whole
# training set is safe.
freq_counts = train["restaurant_id"].value_counts()


def make_prep(numeric, categorical, linear):
    """Fill blanks, scale numbers, one-hot the categories (dropping one level for linear models)."""
    numbers = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    onehot = OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False)
    categories = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", onehot)])
    return ColumnTransformer([("num", numbers, numeric), ("cat", categories, categorical)])


def make_pipe(model, linear, numeric=NUMERIC_FEATURES, categorical=CATEGORICAL_FEATURES):
    """Raw order rows in, prediction out: features -> preprocessing -> model."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_prep(numeric, categorical, linear)),
        ("model", model),
    ])


# ---------- Task 1: framing and baseline ----------
baseline_rmse = root_mean_squared_error(y_test, np.full(len(y_test), y.mean()))
target_rmse = 0.7 * baseline_rmse
print(f"Task 1 - baseline (training mean {y.mean():.2f} min for every order): test RMSE {baseline_rmse:.3f}")
print(f"         success means a final test RMSE of at most {target_rmse:.3f} (30% below baseline)")
write_block(REPORT, "task1_framing", "\n".join([
    "- Target: `delivery_time_min` (regression), measured by RMSE in minutes.",
    f"- Baseline: the training mean ({y.mean():.2f} min) for every order. Test RMSE {baseline_rmse:.3f} (reporting figure only).",
    f"- Success criterion: final test RMSE at most {target_rmse:.3f} min, 30% below the baseline.",
]))

# ---------- Task 2: features, rank check and leakage register ----------
linear_pipe = make_pipe(LinearRegression(), linear=True).fit(train, y)
X_linear = linear_pipe[:-1].transform(train)
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X_linear)), X_linear]))
print(f"Task 2 - rank check: rank {rank} vs columns + 1 = {X_linear.shape[1] + 1}")
assert rank == X_linear.shape[1] + 1, "the linear design matrix has duplicate information"

leakage = pd.DataFrame([
    ("order_id", "excluded", "an identifier; it carries no information about delivery time"),
    ("customer_id", "excluded", "an identifier; customer details are not used for the estimate"),
    ("delivery_time_min", "excluded", "the target itself"),
    ("cancelled", "excluded", "known only after the order; an outcome, not an input"),
    ("refund_issued", "excluded", "known only after the order, and it follows cancellation"),
    ("is_value_outlier", "excluded", "an audit flag added in Part A, not a property of the order"),
    ("prep_time_min", "excluded", "actual kitchen time is known only after cooking; the restaurant's avg_prep_min stands in"),
    ("rider_load", "excluded", "no rider is assigned yet when the customer sees the estimate"),
], columns=["column", "decision", "reason"])
write_block(REPORT, "task2_leakage", leakage.to_markdown(index=False))
write_block(REPORT, "task2_rank", f"- Rank check: rank {rank}, columns + 1 = {X_linear.shape[1] + 1} (they match)")

# ---------- Task 3: linear regression and k-nearest neighbours ----------
kf = KFold(5, shuffle=True, random_state=SEED)


def cv_rmse(pipe):
    scores = -cross_val_score(pipe, train, y, cv=kf, scoring="neg_root_mean_squared_error")
    return scores.mean(), scores.std()


knn_rows = []
for k in range(3, 32, 2):
    mean_rmse, _ = cv_rmse(make_pipe(KNeighborsRegressor(n_neighbors=k), linear=True))
    knn_rows.append({"k": k, "mean_cv_rmse": round(mean_rmse, 3)})
knn_table = pd.DataFrame(knn_rows)
best_k = int(knn_table.loc[knn_table["mean_cv_rmse"].idxmin(), "k"])
print(knn_table.to_string(index=False))
print("Task 3 - best k:", best_k)

feature_names = linear_pipe.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(linear_pipe.named_steps["model"].coef_, index=feature_names)
top3 = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3).round(3)
top3_table = top3.reset_index()
top3_table.columns = ["feature", "coefficient_min"]
print(top3_table.to_string(index=False))
write_block(REPORT, "task3_knn", knn_table.to_markdown(index=False) + f"\n\nBest k: {best_k}")
write_block(REPORT, "task3_linear_top3", top3_table.to_markdown(index=False))

# ---------- Task 4: Ridge, Lasso and ElasticNet ----------
searches = {
    "ridge": (Ridge(), {"model__alpha": np.logspace(-3, 3, 13)}),
    "lasso": (Lasso(max_iter=20000), {"model__alpha": np.logspace(-4, 1, 11)}),
    "elasticnet": (ElasticNet(max_iter=20000), {"model__alpha": np.logspace(-4, 1, 11),
                                                "model__l1_ratio": [0.2, 0.5, 0.8]}),
}
best_regularised = {}
reg_rows = []
for name, (model, grid) in searches.items():
    search = GridSearchCV(make_pipe(model, linear=True), grid, cv=kf,
                          scoring="neg_root_mean_squared_error").fit(train, y)
    best_regularised[name] = search
    params = {key.replace("model__", ""): round(float(value), 5) for key, value in search.best_params_.items()}
    reg_rows.append({"model": name, "best_params": json.dumps(params), "cv_rmse": round(-search.best_score_, 3)})
reg_table = pd.DataFrame(reg_rows)
print(reg_table.to_string(index=False))

lasso_coefs = pd.Series(best_regularised["lasso"].best_estimator_.named_steps["model"].coef_, index=feature_names)
lasso_zero = list(lasso_coefs[lasso_coefs == 0].index)
print("Task 4 - Lasso coefficients exactly zero:", len(lasso_zero), lasso_zero)
write_block(REPORT, "task4_regularised", reg_table.to_markdown(index=False)
            + f"\n\nLasso coefficients exactly zero: {len(lasso_zero)} ({', '.join(lasso_zero) if lasso_zero else 'none'})")

# ---------- Task 5: tree ensembles on one fixed validation split ----------
tr, val = train_test_split(train, test_size=0.2, random_state=SEED)

rf_oob = make_pipe(RandomForestRegressor(n_estimators=300, oob_score=True, random_state=SEED, n_jobs=-1),
                   linear=False).fit(tr, tr[TARGET])
oob_r2 = rf_oob.named_steps["model"].oob_score_
val_r2 = r2_score(val[TARGET], rf_oob.predict(val))
print(f"Task 5 - random forest: out-of-bag R2 {oob_r2:.4f}, validation R2 {val_r2:.4f}")

# XGBoost with early stopping: eval_set does not pass through the pipeline, so prepare the data first
xgb_prep = make_pipe(None, linear=False)[:-1]
X_tr = xgb_prep.fit_transform(tr)
X_val = xgb_prep.transform(val)
XGB_SETTINGS = dict(learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=SEED)
xgb_es = XGBRegressor(n_estimators=2000, early_stopping_rounds=50, **XGB_SETTINGS)
xgb_es.fit(X_tr, tr[TARGET], eval_set=[(X_val, val[TARGET])], verbose=False)
best_iteration = xgb_es.best_iteration
XGB_PARAMS = dict(n_estimators=best_iteration + 1, **XGB_SETTINGS)
print("Task 5 - XGBoost best_iteration:", best_iteration)

# Two importance rankings on the same prepared features
xgb_tr = XGBRegressor(**XGB_PARAMS).fit(X_tr, tr[TARGET])
prep_names = xgb_prep.named_steps["prep"].get_feature_names_out()
builtin = pd.Series(xgb_tr.feature_importances_, index=prep_names).sort_values(ascending=False).head(5)
perm = permutation_importance(xgb_tr, X_val, val[TARGET], n_repeats=5, random_state=SEED,
                              scoring="neg_root_mean_squared_error")
permuted = pd.Series(perm.importances_mean, index=prep_names).sort_values(ascending=False).head(5)
importance_table = pd.DataFrame({
    "rank": range(1, 6),
    "built_in_feature": builtin.index, "built_in_gain_share": builtin.round(4).to_numpy(),
    "permutation_feature": permuted.index, "rmse_increase_min": permuted.round(3).to_numpy(),
})
print(importance_table.to_string(index=False))
write_block(REPORT, "task5_trees", "\n".join([
    f"- Random forest (300 trees, fitted on tr): out-of-bag R2 {oob_r2:.4f}, validation R2 {val_r2:.4f}",
    f"- XGBoost early stopping on val: best_iteration {best_iteration}, so refits use n_estimators = {best_iteration + 1}",
]))
write_block(REPORT, "task5_importance", importance_table.to_markdown(index=False))

# ---------- Task 6: tuned searches and the experiment log ----------
grid_xgb = GridSearchCV(make_pipe(XGBRegressor(**XGB_PARAMS), linear=False),
                        {"model__max_depth": [3, 4, 5], "model__min_child_weight": [1, 5]},
                        cv=kf, scoring="neg_root_mean_squared_error").fit(train, y)
random_rf = RandomizedSearchCV(
    make_pipe(RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1), linear=False),
    {"model__max_depth": [8, 12, 16, None], "model__min_samples_leaf": [5, 10, 20, 40],
     "model__max_features": [1.0, 0.7, 0.5, 0.3]},
    n_iter=20, cv=kf, scoring="neg_root_mean_squared_error", random_state=SEED).fit(train, y)
print("Task 6 - grid search best:", grid_xgb.best_params_, "| random search best:", random_rf.best_params_)

operational_numeric = NUMERIC_FEATURES + OPERATIONAL_COLUMNS
runs = [
    ("linear", make_pipe(LinearRegression(), linear=True), {}, "plain least squares"),
    ("knn_best", make_pipe(KNeighborsRegressor(n_neighbors=best_k), linear=True), {"n_neighbors": best_k},
     "k with the lowest mean CV RMSE"),
    ("ridge", best_regularised["ridge"].best_estimator_, best_regularised["ridge"].best_params_, "GridSearchCV"),
    ("lasso", best_regularised["lasso"].best_estimator_, best_regularised["lasso"].best_params_, "GridSearchCV"),
    ("elasticnet", best_regularised["elasticnet"].best_estimator_, best_regularised["elasticnet"].best_params_,
     "GridSearchCV"),
    ("random_forest", make_pipe(RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1), linear=False),
     {"n_estimators": 300}, "unlimited trees; too large to save"),
    ("random_forest_small", make_pipe(RandomForestRegressor(n_estimators=200, min_samples_leaf=10,
                                                            random_state=SEED, n_jobs=-1), linear=False),
     {"n_estimators": 200, "min_samples_leaf": 10}, "size-limited"),
    ("xgboost_early_stopped", make_pipe(XGBRegressor(**XGB_PARAMS), linear=False), XGB_PARAMS,
     "n_estimators = best_iteration + 1"),
    ("grid_search_best", grid_xgb.best_estimator_, grid_xgb.best_params_, "GridSearchCV over XGBoost"),
    ("random_search_best", random_rf.best_estimator_, random_rf.best_params_,
     "RandomizedSearchCV over random forest, n_iter=20"),
    ("variant_raw_features", make_pipe(XGBRegressor(**XGB_PARAMS), linear=False,
                                       numeric=RAW_NUMERIC_FEATURES, categorical=RAW_CATEGORICAL_FEATURES),
     XGB_PARAMS, "feature variant: no engineered features"),
    ("variant_plus_operational", make_pipe(XGBRegressor(**XGB_PARAMS), linear=False, numeric=operational_numeric),
     XGB_PARAMS, "feature variant: adds prep_time_min and rider_load, which are unknown at estimate time"),
]


def params_json(params):
    clean = {key.replace("model__", ""): value for key, value in params.items()}
    return json.dumps(clean, default=str)


log_rows = []
for run_id, pipe, params, notes in runs:
    cv_mean, cv_std = cv_rmse(pipe)
    val_fit = clone(pipe).fit(tr, tr[TARGET])
    val_rmse = root_mean_squared_error(val[TARGET], val_fit.predict(val))
    log_rows.append({"run_id": run_id, "model": type(pipe.named_steps["model"]).__name__,
                     "data_version": data_version, "params_json": params_json(params),
                     "cv_rmse_mean": round(cv_mean, 4), "cv_rmse_std": round(cv_std, 4),
                     "val_rmse": round(val_rmse, 4), "test_rmse": None, "test_mae": None, "test_r2": None,
                     "notes": notes})
    print(f"  {run_id:26s} CV RMSE {cv_mean:.3f} (+/- {cv_std:.3f}) | val RMSE {val_rmse:.3f}")

# Choose the final model by mean CV RMSE, among models that can ship: the unlimited forest is too
# large to save, and the operational variant uses inputs we do not have at estimate time.
candidates = [row for row in log_rows if row["run_id"] not in ("random_forest", "variant_plus_operational")]
chosen = min(candidates, key=lambda row: row["cv_rmse_mean"])
chosen_pipe = dict((run_id, pipe) for run_id, pipe, _, _ in runs)[chosen["run_id"]]
final_pipe = clone(chosen_pipe).fit(train, y)
test_pred = final_pipe.predict(test)
test_rmse = root_mean_squared_error(y_test, test_pred)
test_mae = mean_absolute_error(y_test, test_pred)
test_r2 = r2_score(y_test, test_pred)
log_rows.append({**chosen, "run_id": "FINAL", "test_rmse": round(test_rmse, 4), "test_mae": round(test_mae, 4),
                 "test_r2": round(test_r2, 4), "notes": f"chosen: {chosen['run_id']}, refit on the full training set"})
log = pd.DataFrame(log_rows)
log.to_csv(LOG_PATH, index=False, lineterminator="\n")

improvement = 1 - test_rmse / baseline_rmse
print(f"FINAL ({chosen['run_id']}): test RMSE {test_rmse:.3f}, MAE {test_mae:.3f}, R2 {test_r2:.4f}")
print(f"         {improvement:.1%} below the baseline RMSE -> success: {test_rmse <= target_rmse}")
write_block(REPORT, "task6_log", log.drop(columns=["data_version"]).to_markdown(index=False))
write_block(REPORT, "task6_final", "\n".join([
    f"- Chosen model: {chosen['run_id']} (lowest mean CV RMSE among models that can ship)",
    f"- Test RMSE {test_rmse:.3f}, MAE {test_mae:.3f}, R2 {test_r2:.4f}",
    f"- {improvement:.1%} below the baseline test RMSE of {baseline_rmse:.3f}; success criterion met: {test_rmse <= target_rmse}",
    f"- data_version (SHA-256 of data/train.csv): {data_version}",
]))

# ---------- Task 7: residuals and segments on the test set ----------
residual = y_test - test_pred
segments = test.assign(residual=residual)
distance_bands = pd.cut(segments["distance_km"], bins=[0, 3, 7, np.inf], labels=["0-3 km", "3-7 km", "7+ km"])
segments["distance_segment"] = distance_bands.cat.add_categories("distance missing").fillna("distance missing").astype(str)


def segment_table(column, order):
    rows = []
    for value in order:
        part = segments[segments[column] == value]
        rows.append({column: value, "orders": len(part),
                     "rmse": round(float(np.sqrt((part["residual"] ** 2).mean())), 3),
                     "residual_sd": round(float(part["residual"].std()), 3)})
    return pd.DataFrame(rows)


city_table = segment_table("city", sorted(segments["city"].unique()))
distance_table = segment_table("distance_segment", ["0-3 km", "3-7 km", "7+ km", "distance missing"])
print(f"Task 7 - residual mean {residual.mean():.3f}, SD {residual.std():.3f}")
print(city_table.to_string(index=False))
print(distance_table.to_string(index=False))
write_block(REPORT, "task7_residuals", f"- Residual (actual - predicted) on test: mean {residual.mean():.3f} min, SD {residual.std():.3f} min")
write_block(REPORT, "task7_city", city_table.to_markdown(index=False))
write_block(REPORT, "task7_distance", "Distance bands: 0-3 km, 3-7 km, more than 7 km, plus orders with no distance.\n\n"
            + distance_table.to_markdown(index=False))

# ---------- Task 8: save, check and reload the pipeline ----------
joblib.dump(final_pipe, MODEL_PATH, compress=3)
size_kb = os.path.getsize(MODEL_PATH) / 1024
size_mb = size_kb / 1024
with open(MODEL_PATH, "rb") as f:
    model_sha = hashlib.sha256(f.read()).hexdigest()
assert size_mb < 25, "the model file is too large for the repo"
reloaded = joblib.load(MODEL_PATH)
five = test.head(5)
sample = pd.DataFrame({"order_id": five["order_id"], "actual": five[TARGET],
                       "predicted": reloaded.predict(five).round(2)})
print(f"Task 8 - saved {MODEL_PATH}: {size_kb:.1f} KB, SHA-256 {model_sha}")
print(sample.to_string(index=False))
write_block(REPORT, "task8_artefact", "\n".join([
    f"- File: `{MODEL_PATH}`, {size_kb:.1f} KB (limit 25 MB)",
    f"- SHA-256: {model_sha}",
    "",
    sample.to_markdown(index=False),
]))
print("Wrote", REPORT, "and", LOG_PATH)