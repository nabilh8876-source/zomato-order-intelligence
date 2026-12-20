"""Part B Stage 3: a PyTorch neural-network challenger for the cancellation task.

Run from the repo root after scripts/partB_cancel.py:
PYTHONPATH=. python scripts/partB_neural.py
"""
import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.utils import write_block

REPORT = "reports/partB_neural_challenger.md"
STAGE2_MODEL = "models/cancel_pipeline.joblib"
STAGE2_THRESHOLD = "models/cancel_threshold.json"
MLP_PATH = "models/cancel_mlp.pt"
TARGET = "cancelled"
SEED = 42
COST_MISSED = 120   # INR, same costs as Stage 2
COST_FLAG = 15
BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(1)                 # one thread so every run gives the same numbers
torch.use_deterministic_algorithms(True)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y = train[TARGET].to_numpy()
y_test = test[TARGET].to_numpy()

# The same fitted preprocessing as Stage 2: every step of the saved pipeline except the model
stage2 = joblib.load(STAGE2_MODEL)
prep = stage2[:-1]
X_all = np.asarray(prep.transform(train), dtype=np.float32)
X_test = np.asarray(prep.transform(test), dtype=np.float32)
n_inputs = X_all.shape[1]

# 20 percent of the training set is held out for validation (stratified, seed 42)
tr_idx, val_idx = train_test_split(np.arange(len(train)), test_size=0.2, stratify=y, random_state=SEED)
X_tr, y_tr = X_all[tr_idx], y[tr_idx]
X_val, y_val = X_all[val_idx], y[val_idx]


# ---------- Task 17: the model ----------
class CancelMLP(nn.Module):
    """inputs -> 64 -> 32 -> 1 logit. Each hidden linear layer: batch norm, then ReLU. Nothing after the output."""

    def __init__(self, n_inputs):
        super().__init__()
        self.hidden1 = nn.Linear(n_inputs, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.hidden2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.output = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        for layer in (self.hidden1, self.hidden2, self.output):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")   # He initialisation
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.relu(self.bn1(self.hidden1(x)))
        x = self.relu(self.bn2(self.hidden2(x)))
        return self.output(x).squeeze(1)


def predict_logits(model, X):
    """Evaluation mode (batch norm uses its running averages) with gradient tracking disabled."""
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(X))


model = CancelMLP(n_inputs)
sizes = [n_inputs, 64, 32, 1]
linear_params = sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))   # inputs x outputs + biases
batchnorm_params = 2 * (64 + 32)                                        # one scale and one shift per unit
by_formula = linear_params + batchnorm_params
by_pytorch = sum(p.numel() for p in model.parameters())
assert by_formula == by_pytorch, "parameter counts differ"
print(f"Task 17 - {n_inputs} inputs; parameters by formula {by_formula} = by PyTorch {by_pytorch}")
write_block(REPORT, "task17_model", "\n".join([
    f"- Input features after the Stage 2 preprocessing: {n_inputs}",
    "- Layers: Linear(inputs, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU -> Linear(32, 1)",
    "- The output layer gives one logit, with no batch norm and no ReLU after it. Linear weights use He (Kaiming) initialisation, biases start at 0.",
    f"- Parameters by formula: linear ({n_inputs}x64+64) + (64x32+32) + (32x1+1) = {linear_params}, "
    f"plus batch-norm scale and shift 2x(64+32) = {batchnorm_params}, total {by_formula}",
    f"- Parameters by `sum(p.numel() for p in model.parameters())`: {by_pytorch} (assert equal: passed)",
]))

# ---------- Task 18: loss and optimiser ----------
pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())
loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
print(f"Task 18 - BCEWithLogitsLoss with pos_weight {pos_weight:.3f}, Adam lr 0.001")
write_block(REPORT, "task18_loss", "\n".join([
    f"- Loss: `BCEWithLogitsLoss` (sigmoid and binary cross-entropy in one step) with pos_weight = negatives / positives "
    f"in the training part = {pos_weight:.3f}, so a missed cancellation weighs about that many times more.",
    "- Optimiser: Adam, learning rate 0.001.",
    "- Scheduler: ReduceLROnPlateau on validation PR-AUC (halves the rate after 3 epochs without improvement).",
]))

# ---------- Tasks 19 and 20: training loop, scheduler, early stopping ----------
loader = DataLoader(TensorDataset(torch.as_tensor(X_tr), torch.as_tensor(y_tr, dtype=torch.float32)),
                    batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(SEED))
y_val_t = torch.as_tensor(y_val, dtype=torch.float32)
rows, best_pr_auc, best_epoch, bad_epochs, best_val_logits = [], -1.0, 0, 0, None
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()           # 1. zero the gradients
        logits = model(xb)              # 2. forward pass
        loss = loss_fn(logits, yb)      # 3. loss
        loss.backward()                 # 4. backward pass
        optimizer.step()                # 5. optimiser step
        total += loss.item() * len(xb)
    train_loss = total / len(X_tr)
    val_logits = predict_logits(model, X_val)
    val_loss = loss_fn(val_logits, y_val_t).item()
    val_pr_auc = average_precision_score(y_val, torch.sigmoid(val_logits).numpy())
    lr = optimizer.param_groups[0]["lr"]   # the rate used in this epoch
    scheduler.step(val_pr_auc)
    note = ""
    if val_pr_auc > best_pr_auc:
        best_pr_auc, best_epoch, bad_epochs = val_pr_auc, epoch, 0
        best_val_logits = val_logits.clone()
        torch.save(model.state_dict(), MLP_PATH)
        note = "best so far, saved"
    else:
        bad_epochs += 1
    if bad_epochs >= PATIENCE:
        note = f"early stop ({PATIENCE} epochs without improvement)"
    rows.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_loss": round(val_loss, 4),
                 "val_pr_auc": round(val_pr_auc, 4), "learning_rate": lr, "note": note})
    print(f"  epoch {epoch:2d} train loss {train_loss:.4f} val loss {val_loss:.4f} val PR-AUC {val_pr_auc:.4f} lr {lr:g} {note}")
    if bad_epochs >= PATIENCE:
        break
stop_text = (f"Early stopping triggered at epoch {epoch}" if bad_epochs >= PATIENCE
             else f"No early stop: the {MAX_EPOCHS}-epoch cap was reached")

# Reload the best weights into a fresh model; its validation logits must match
fresh = CancelMLP(n_inputs)
fresh.load_state_dict(torch.load(MLP_PATH, weights_only=True))
reload_gap = float((predict_logits(fresh, X_val) - best_val_logits).abs().max())
assert reload_gap <= 1e-6, "reloaded checkpoint gives different logits"
print(f"Tasks 19-20 - best epoch {best_epoch} (val PR-AUC {best_pr_auc:.4f}); {stop_text}; reload gap {reload_gap:.2e}")
write_block(REPORT, "task19_training", "\n".join([
    f"- Training part {len(X_tr)} orders, validation {len(X_val)} orders (20 percent, stratified, seed 42).",
    f"- DataLoader: mini-batches of {BATCH_SIZE}, shuffled every epoch. Each batch: zero gradients, forward pass, loss, "
    "backward pass, optimiser step. Validation runs in eval mode inside `torch.no_grad()`.",
]))
write_block(REPORT, "task20_epochs", pd.DataFrame(rows).to_markdown(index=False) + "\n\n" + "\n".join([
    f"- Best epoch {best_epoch}, validation PR-AUC {best_pr_auc:.4f}. {stop_text}.",
    f"- Best weights saved to `{MLP_PATH}`, reloaded into a new model: largest validation logit difference "
    f"{reload_gap:.2e} (assert within 1e-6: passed).",
]))


# ---------- Task 21: test-set comparison at the Stage 2 threshold rule ----------
def metrics_at(y_true, probability, threshold):
    predicted = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {"precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
            "cost_per_1000": (COST_MISSED * fn + COST_FLAG * fp) / len(y_true) * 1000}


# Same rule as Stage 2: thresholds 0.05 to 0.95, cheapest on held-out (here validation) predictions, ties -> lowest
val_probability = torch.sigmoid(best_val_logits).numpy()
thresholds = np.round(np.arange(5, 96) / 100, 2)
val_costs = [metrics_at(y_val, val_probability, t)["cost_per_1000"] for t in thresholds]
mlp_threshold = float(thresholds[int(np.argmin(val_costs))])
with open(STAGE2_THRESHOLD, encoding="utf-8") as f:
    stage2_info = json.load(f)

mlp_test = torch.sigmoid(predict_logits(fresh, X_test)).numpy()
tree_test = stage2.predict_proba(test)[:, 1]
comparison = []
for name, probability, threshold, chosen_on in [
        (stage2_info["model"], tree_test, stage2_info["threshold"], "training out-of-fold"),
        ("neural_network_mlp", mlp_test, mlp_threshold, "validation set")]:
    m = metrics_at(y_test, probability, threshold)
    comparison.append({"model": name, "threshold": threshold, "threshold_chosen_on": chosen_on,
                       "pr_auc": round(average_precision_score(y_test, probability), 4),
                       "recall": round(m["recall"], 4), "precision": round(m["precision"], 4),
                       "cost_inr_per_1000": round(m["cost_per_1000"], 2)})
comparison = pd.DataFrame(comparison)
flag_nobody = metrics_at(y_test, np.zeros(len(y_test)), 0.5)["cost_per_1000"]
print(comparison.to_string(index=False))
write_block(REPORT, "task21_comparison", comparison.to_markdown(index=False) + "\n\n"
            + f"- Same test set ({len(test)} orders) for both. Flagging nobody would cost {flag_nobody:.2f} INR per 1,000 orders.")
print("Wrote", REPORT)
