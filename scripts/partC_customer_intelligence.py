"""Part C: customer segments, anomaly detection and item-based recommendations.

Run from the repo root after both Part A scripts:
PYTHONPATH=. python scripts/partC_customer_intelligence.py
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.utils import write_block

REPORT = "reports/partC_customer_intelligence.md"
SEED = 42

# ---------- Task 1: K-Means segments ----------
customers = pd.read_csv("data/customers.csv")
SEGMENT_FEATURES = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
X = StandardScaler().fit_transform(customers[SEGMENT_FEATURES])
distances = squareform(pdist(X))   # every pairwise distance between the 1,800 customers

k_rows = []
fits = {}
for k in range(2, 8):
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    fits[k] = kmeans
    same = kmeans.labels_[:, None] == kmeans.labels_[None, :]
    np.fill_diagonal(same, False)
    largest_within = distances[same].max()          # widest cluster
    smallest_between = distances[~same & ~np.eye(len(X), dtype=bool)].min()   # closest two clusters
    k_rows.append({"K": k, "inertia": round(kmeans.inertia_, 1),
                   "dunn_index": round(smallest_between / largest_within, 4)})
k_table = pd.DataFrame(k_rows)
CHOSEN_K = int(k_table.loc[k_table["dunn_index"].idxmax(), "K"])
print(k_table.to_string(index=False))
print("Task 1 - K with the highest Dunn index:", CHOSEN_K)
write_block(REPORT, "task1_k_table", k_table.to_markdown(index=False) + f"\n\nChosen K: {CHOSEN_K}")

# ---------- Task 2: profiles and PCA ----------
kmeans = fits[CHOSEN_K]
customers["segment"] = kmeans.labels_
profiles = customers.groupby("segment")[SEGMENT_FEATURES].mean().round(2)
profiles.insert(0, "customers", customers["segment"].value_counts().sort_index())
print(profiles.to_string())

pca = PCA(random_state=SEED).fit(X)
ratios = pca.explained_variance_ratio_
assert abs(ratios.sum() - 1) < 1e-6, "explained-variance ratios do not sum to 1"
needed_95 = int(np.searchsorted(np.cumsum(ratios), 0.95) + 1)
centres_2d = pca.transform(kmeans.cluster_centers_)[:, :2]
pca_table = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(4)], "explained_variance_ratio": ratios.round(4),
                          "cumulative": np.cumsum(ratios).round(4)})
centre_table = pd.DataFrame({"segment": range(CHOSEN_K), "pc1": centres_2d[:, 0].round(3),
                             "pc2": centres_2d[:, 1].round(3)})
print(pca_table.to_string(index=False))
print("Task 2 - components needed for 95%:", needed_95)
print(centre_table.to_string(index=False))
write_block(REPORT, "task2_profiles", profiles.to_markdown())
write_block(REPORT, "task2_pca", pca_table.to_markdown(index=False)
            + f"\n\nComponents needed for 95% of the variance: {needed_95}\n\nCentroids in PCA space:\n\n"
            + centre_table.to_markdown(index=False))

# ---------- Task 3: three anomaly detectors ----------
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
orders[NUMERIC] = orders[NUMERIC].fillna(orders[NUMERIC].median())
truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
present = truth_ids & set(orders["order_id"])
print(f"Task 3 - {len(orders)} orders; {len(present)} of the {len(truth_ids)} planted anomalies survived cleaning")


def score(name, flagged_mask):
    flagged = set(orders.loc[flagged_mask, "order_id"])
    tp = len(flagged & present)
    precision = tp / len(flagged) if flagged else 0.0
    recall = tp / len(present)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"method": name, "flagged": len(flagged), "true_positives": tp, "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(f1, 4)}


value = orders["order_value_inr"]
z = (value - value.mean()) / value.std()
q1, q3 = value.quantile(0.25), value.quantile(0.75)
low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


def isolation_flags(contamination):
    forest = IsolationForest(contamination=contamination, random_state=SEED).fit(orders[NUMERIC])
    return forest.predict(orders[NUMERIC]) == -1


detector_table = pd.DataFrame([
    score("|z| > 3 on order_value_inr", (z.abs() > 3).to_numpy()),
    score(f"IQR fences on order_value_inr ({low:.0f} to {high:.0f})", ((value < low) | (value > high)).to_numpy()),
    score("IsolationForest, contamination 0.01", isolation_flags(0.01)),
])
print(detector_table.to_string(index=False))
write_block(REPORT, "task3_detectors", f"- Recall denominator: the {len(present)} planted anomalies still present after "
            f"cleaning (out of {len(truth_ids)}), in {len(orders)} orders (train + test, blanks filled with medians).\n\n"
            + detector_table.to_markdown(index=False))

# ---------- Task 4: sensitivity of the isolation forest ----------
sensitivity = pd.DataFrame([score(f"IsolationForest, contamination {c}", isolation_flags(c))
                            for c in (0.005, 0.01, 0.02)])
print(sensitivity.to_string(index=False))
write_block(REPORT, "task4_sensitivity", sensitivity.to_markdown(index=False))

# ---------- Task 5: item-based collaborative filtering ----------
ratings = pd.read_csv("data/interactions.csv")
N_USERS, N_ITEMS = 3000, 80
sparsity = 1 - len(ratings) / (N_USERS * N_ITEMS)
fit_part, held_out = train_test_split(ratings, test_size=0.2, random_state=SEED)


class ItemCF:
    """Item-item cosine similarity on mean-centred ratings, top 10 positive neighbours."""

    def __init__(self, data):
        self.R = np.full((N_USERS + 1, N_ITEMS + 1), np.nan)          # index = real ids, row/col 0 unused
        self.R[data["user_id"].to_numpy(), data["restaurant_id"].to_numpy()] = data["rating"].to_numpy()
        self.global_mean = data["rating"].mean()
        rated = ~np.isnan(self.R)
        counts = rated.sum(axis=1)
        sums = np.where(rated, self.R, 0).sum(axis=1)
        self.user_mean = np.divide(sums, counts, out=np.full(len(counts), np.nan), where=counts > 0)
        self.centred = np.where(rated, self.R - self.user_mean[:, None], 0.0)
        norms = np.linalg.norm(self.centred, axis=0)
        dot = self.centred.T @ self.centred
        with np.errstate(divide="ignore", invalid="ignore"):
            self.sim = np.where(np.outer(norms, norms) > 0, dot / np.outer(norms, norms), 0.0)
        self.rated = rated

    def predict(self, user, item):
        if np.isnan(self.user_mean[user]):
            return self.global_mean
        neighbours = np.where(self.rated[user] & (self.sim[item] > 0))[0]
        neighbours = neighbours[neighbours != item]
        if len(neighbours) == 0:
            return self.user_mean[user]
        order = np.lexsort((neighbours, -self.sim[item, neighbours]))   # most similar first, ties: smaller id
        top = neighbours[order][:10]
        weights = self.sim[item, top]
        return self.user_mean[user] + (weights * self.centred[user, top]).sum() / np.abs(weights).sum()


model = ItemCF(fit_part)
actual = held_out["rating"].to_numpy()
predicted = np.array([model.predict(u, i) for u, i in zip(held_out["user_id"], held_out["restaurant_id"])])
rmse_global = float(np.sqrt(((actual - model.global_mean) ** 2).mean()))
rmse_cf = float(np.sqrt(((actual - predicted) ** 2).mean()))
print(f"Task 5 - sparsity {sparsity:.4f}; test RMSE global mean {rmse_global:.4f}, item-based CF {rmse_cf:.4f}")

full_model = ItemCF(ratings)
rec_rows = []
for user in (1, 2, 3):
    unrated = [i for i in range(1, N_ITEMS + 1) if not full_model.rated[user, i]]
    scored = sorted(((round(full_model.predict(user, i), 6), i) for i in unrated), key=lambda t: (-t[0], t[1]))[:5]
    rec_rows.append({"user_id": user, "top_5_restaurants": ", ".join(str(i) for _, i in scored),
                     "predicted_ratings": ", ".join(f"{p:.3f}" for p, _ in scored)})
rec_table = pd.DataFrame(rec_rows)
print(rec_table.to_string(index=False))
write_block(REPORT, "task5_cf", "\n".join([
    f"- Sparsity: 1 - {len(ratings)} / ({N_USERS} x {N_ITEMS}) = {sparsity:.4f}",
    f"- Held-out 20% ({len(held_out)} ratings): RMSE global mean {rmse_global:.4f}, item-based CF {rmse_cf:.4f}",
    "",
    rec_table.to_markdown(index=False),
]))
print("Wrote", REPORT)