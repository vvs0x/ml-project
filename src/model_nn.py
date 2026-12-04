"""Neural network (multi-layer perceptron) on top of the embeddings, in PyTorch.

Input  = [symptom embedding | product embedding | tabular features], all standardised.
Output = one logit per label; sigmoid turns it into a probability (labels are independent
         yes/no questions, so we use sigmoid + binary cross-entropy, not softmax).
"""
import copy
import itertools
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from . import config


# ======================================================================= inputs
def build_inputs(split, parts, symptom_vecs, product_vecs, tabular_vecs):
    """Concatenate the chosen input blocks for one split.

    parts: tuple containing any of "symptoms", "product", "tabular".
    *_vecs: dicts {split_name: array}.
    """
    blocks = []
    if "symptoms" in parts:
        blocks.append(symptom_vecs[split])
    if "product" in parts:
        blocks.append(product_vecs[split])
    if "tabular" in parts:
        blocks.append(tabular_vecs[split])
    return np.hstack(blocks).astype(np.float32)


def scale_inputs(X_train, X_val, X_test=None):
    """Standardise every input column using the TRAINING mean and std only."""
    scaler = StandardScaler().fit(X_train)
    out = [scaler.transform(X_train), scaler.transform(X_val)]
    if X_test is not None:
        out.append(scaler.transform(X_test))
    return [x.astype(np.float32) for x in out]


# ======================================================================= model
class MLP(nn.Module):
    """input -> hidden1 -> hidden2 -> n_labels, with ReLU and dropout in between."""

    def __init__(self, n_inputs, n_labels, hidden=(256, 64), dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, hidden[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden[1], n_labels),   # raw scores (logits); sigmoid is inside the loss
        )

    def forward(self, x):
        return self.net(x)


def macro_auc(Y, P):
    """Average ROC-AUC over labels (each label counts equally, however rare)."""
    return float(np.mean([roc_auc_score(Y[:, j], P[:, j]) for j in range(Y.shape[1])]))


def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X))).numpy()


def train_mlp(X_train, Y_train, X_val, Y_val, hidden=(256, 64), dropout=0.3, lr=1e-3,
              batch_size=256, max_epochs=50, patience=5, seed=config.SEED, verbose=False):
    """Train with Adam and BCEWithLogitsLoss(pos_weight). Early stopping on validation macro-AUC:
    after every epoch we measure val macro-AUC, keep the best weights, and stop if it has not
    improved for `patience` epochs."""
    config.set_seeds(seed)
    model = MLP(X_train.shape[1], Y_train.shape[1], hidden, dropout)

    # pos_weight = (#negatives / #positives) per label, from TRAIN. A rare label like DEATH
    # gets a big weight so that missing a positive costs as much as many false alarms.
    pos = Y_train.sum(axis=0)
    pos_weight = torch.tensor((len(Y_train) - pos) / pos, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)

    Xt, Yt = torch.tensor(X_train), torch.tensor(Y_train)
    generator = torch.Generator().manual_seed(seed)
    best_auc, best_state, best_epoch, history = -1.0, None, 0, []

    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(Xt), generator=generator)
        total = 0.0
        for start in range(0, len(Xt), batch_size):
            idx = order[start:start + batch_size]
            optimiser.zero_grad()
            loss = loss_fn(model(Xt[idx]), Yt[idx])
            loss.backward()
            optimiser.step()
            total += loss.item() * len(idx)

        val_auc = macro_auc(Y_val, predict_proba(model, X_val))
        history.append({"epoch": epoch, "train_loss": total / len(Xt), "val_macro_auc": val_auc})
        if verbose:
            print(f"epoch {epoch:2d}  loss {total / len(Xt):.4f}  val macro-AUC {val_auc:.4f}")
        if val_auc > best_auc:
            best_auc, best_state, best_epoch = val_auc, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)   # go back to the best epoch
    return model, {"best_val_macro_auc": best_auc, "best_epoch": best_epoch,
                   "history": pd.DataFrame(history)}


# ======================================================================= search + ablations
SEARCH_GRID = {
    "hidden": [(256, 64), (512, 128)],
    "dropout": [0.2, 0.3, 0.5],
    "lr": [1e-3, 3e-4],
}


SEARCH_SEEDS = [42, 43, 44]   # validation AUC is noisy, so every setting is averaged over 3 seeds


def mean_val_auc(X_train, Y_train, X_val, Y_val, seeds=SEARCH_SEEDS, **params):
    """Train once per seed with the same settings; return the average best validation macro-AUC."""
    aucs, epochs = [], []
    for seed in seeds:
        _, info = train_mlp(X_train, Y_train, X_val, Y_val, seed=seed, **params)
        aucs.append(info["best_val_macro_auc"])
        epochs.append(info["best_epoch"])
    return float(np.mean(aucs)), float(np.std(aucs)), float(np.mean(epochs))


def hyperparameter_search(X_train, Y_train, X_val, Y_val, grid=SEARCH_GRID):
    """Try every combination in the (small) grid; judged on VALIDATION macro-AUC only."""
    rows = []
    for hidden, dropout, lr in itertools.product(grid["hidden"], grid["dropout"], grid["lr"]):
        start = time.time()
        auc, sd, epochs = mean_val_auc(X_train, Y_train, X_val, Y_val,
                                       hidden=hidden, dropout=dropout, lr=lr)
        rows.append({"hidden": str(hidden), "dropout": dropout, "lr": lr,
                     "val_macro_auc_mean": round(auc, 4), "val_macro_auc_sd": round(sd, 4),
                     "mean_best_epoch": round(epochs, 1),
                     "seconds": round(time.time() - start, 1)})
        print(rows[-1])
    table = (pd.DataFrame(rows).sort_values("val_macro_auc_mean", ascending=False)
             .reset_index(drop=True))
    best = table.iloc[0]
    best_params = {"hidden": tuple(int(h) for h in best["hidden"].strip("()").split(",")),
                   "dropout": float(best["dropout"]), "lr": float(best["lr"])}
    return table, best_params


ABLATIONS = {
    "(a) symptoms": ("symptoms",),
    "(b) + product": ("symptoms", "product"),
    "(c) + tabular": ("symptoms", "product", "tabular"),
    # Extra: the same information the logistic regression gets (no product), so the comparison
    # with the baseline isolates "embeddings + NN" from "having product information".
    "(d) symptoms + tabular (no product)": ("symptoms", "tabular"),
}
