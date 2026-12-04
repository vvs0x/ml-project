"""Evaluation on the 2016-17 test set.

Nothing in this file makes a choice using the test set: the threshold for ANY_SERIOUS is picked
on validation and then simply applied to test.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from . import config
from .plots import BLUE, GREY, INK_2, MODEL_COLORS, ORANGE, save


# ======================================================================= basic metrics
def per_label_metrics(Y, predictions, labels):
    """Long table: one row per (model, label) with ROC-AUC, PR-AUC and the positive rate.
    predictions: {model_name: probability matrix}."""
    rows = []
    for model, P in predictions.items():
        for j, label in enumerate(labels):
            rows.append({"model": model, "label": label,
                         "roc_auc": roc_auc_score(Y[:, j], P[:, j]),
                         "pr_auc": average_precision_score(Y[:, j], P[:, j]),
                         "positive_rate": Y[:, j].mean()})
    return pd.DataFrame(rows)


def macro_auc(Y, P):
    """Mean ROC-AUC over labels. Labels with only one class in Y are skipped."""
    aucs = [roc_auc_score(Y[:, j], P[:, j]) for j in range(Y.shape[1]) if 0 < Y[:, j].sum() < len(Y)]
    return float(np.mean(aucs))


def summary_table(Y, predictions, labels):
    """Wide table: rows = labels + MACRO, columns = ROC-AUC / PR-AUC per model."""
    long = per_label_metrics(Y, predictions, labels)
    roc = long.pivot(index="label", columns="model", values="roc_auc").loc[labels]
    pr = long.pivot(index="label", columns="model", values="pr_auc").loc[labels]
    roc.loc["MACRO"] = roc.mean()
    pr.loc["MACRO"] = pr.mean()
    roc.columns = [f"ROC-AUC {c}" for c in roc.columns]
    pr.columns = [f"PR-AUC {c}" for c in pr.columns]
    return pd.concat([roc, pr], axis=1)


# ======================================================================= rare symptoms
def rare_symptom_mask(df, train_counts, threshold=config.MIN_SYMPTOM_FREQ):
    """True for reports with at least one symptom seen fewer than `threshold` times in TRAIN
    (this includes symptoms never seen in train)."""
    return np.array([any(train_counts.get(s, 0) < threshold for s in lst) for lst in df["symptom_list"]])


def group_comparison(Y, predictions, groups):
    """Macro-AUC and ANY_SERIOUS AUC for each model inside each group of reports.
    groups: {group_name: boolean mask}."""
    rows = []
    for gname, mask in groups.items():
        for model, P in predictions.items():
            rows.append({"group": gname, "n_reports": int(mask.sum()), "model": model,
                         "macro_auc": macro_auc(Y[mask], P[mask]),
                         "any_serious_auc": roc_auc_score(Y[mask, -1], P[mask, -1]),
                         "any_serious_rate": Y[mask, -1].mean()})
    return pd.DataFrame(rows)


# ======================================================================= bootstrap
def bootstrap_difference(Y, P_a, P_b, n_boot=1000, seed=config.SEED):
    """95% bootstrap confidence interval for AUC(model a) - AUC(model b).

    We resample test REPORTS with replacement, recompute both AUCs on the same resample, and
    look at the spread of the difference. If the interval excludes 0 the difference is unlikely
    to be luck of the particular test sample.
    Returns a dict for macro-AUC and for ANY_SERIOUS (last column).
    """
    rng = np.random.default_rng(seed)
    n = len(Y)
    diffs_macro, diffs_serious = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        Yb = Y[idx]
        diffs_macro.append(macro_auc(Yb, P_a[idx]) - macro_auc(Yb, P_b[idx]))
        diffs_serious.append(roc_auc_score(Yb[:, -1], P_a[idx, -1]) - roc_auc_score(Yb[:, -1], P_b[idx, -1]))
    out = {}
    for name, diffs, point in [
        ("macro_auc", diffs_macro, macro_auc(Y, P_a) - macro_auc(Y, P_b)),
        ("any_serious_auc", diffs_serious, roc_auc_score(Y[:, -1], P_a[:, -1]) - roc_auc_score(Y[:, -1], P_b[:, -1])),
    ]:
        low, high = np.percentile(diffs, [2.5, 97.5])
        out[name] = {"diff": point, "ci_low": low, "ci_high": high,
                     "share_of_resamples_a_better": float(np.mean(np.array(diffs) > 0))}
    return out


# ======================================================================= threshold for ANY_SERIOUS
def choose_threshold(y_val, p_val):
    """Threshold that maximises F1 on VALIDATION (never on test)."""
    candidates = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y_val, p_val >= t) for t in candidates]
    return float(candidates[int(np.argmax(f1s))])


def threshold_report(y, p, threshold):
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"threshold": threshold, "precision": precision_score(y, pred), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "flagged_share": float(pred.mean())}


# ======================================================================= figures
def plot_roc_any_serious(y, predictions):
    fig, ax = plt.subplots(figsize=(7, 6))
    for model, P in predictions.items():
        fpr, tpr, _ = roc_curve(y, P[:, -1])
        auc = roc_auc_score(y, P[:, -1])
        ax.plot(fpr, tpr, color=MODEL_COLORS[model], linewidth=2, label=f"{model} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1, label="chance (AUC 0.5)")
    ax.set_title("ANY_SERIOUS: ROC curve on test (2016–17)")
    ax.set_xlabel("False positive rate (non-serious reports flagged)")
    ax.set_ylabel("True positive rate (serious reports caught)")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")
    return save(fig, "eval_roc_any_serious")


def plot_confusion(reports_by_model):
    """Side-by-side confusion matrices. reports_by_model: {model: threshold_report dict}."""
    fig, axes = plt.subplots(1, len(reports_by_model), figsize=(11, 5))
    for ax, (model, r) in zip(np.atleast_1d(axes), reports_by_model.items()):
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax.imshow(cm, cmap="Blues")
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=15,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["not serious", "serious"])
        ax.set_yticks([0, 1], ["not serious", "serious"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{model}  (threshold {r['threshold']:.2f})\nprecision {r['precision']:.2f} · "
                     f"recall {r['recall']:.2f}", fontsize=13)
    fig.suptitle("ANY_SERIOUS on test, threshold chosen on validation", fontsize=16, fontweight="bold")
    fig.tight_layout()
    return save(fig, "eval_confusion_any_serious")


def plot_per_label_auc(table, models=("LogReg", "NN")):
    labels = list(table.index)
    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(12, 5.6))
    for k, model in enumerate(models):
        vals = table[f"ROC-AUC {model}"].values
        ax.bar(x + (k - 0.5) * width, vals, width * 0.92, color=MODEL_COLORS[model], label=model)
    ax.axhline(0.5, color=GREY, linestyle="--", linewidth=1)
    ax.set_xticks(x, [l.replace("_", "\n") for l in labels], fontsize=10)
    ax.set_ylim(0.45, 1.0)
    ax.set_ylabel("ROC-AUC on test")
    ax.set_title("ROC-AUC per outcome on test (2016–17)")
    ax.legend(loc="upper left", ncol=2)
    ax.grid(axis="x", visible=False)
    return save(fig, "eval_per_label_auc")


def plot_group_comparison(groups_table, metric="macro_auc", models=("LogReg", "NN"), name="eval_rare_vs_common"):
    groups = list(dict.fromkeys(groups_table["group"]))
    x = np.arange(len(groups))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 5.6))
    for k, model in enumerate(models):
        sub = groups_table[groups_table["model"] == model].set_index("group").loc[groups]
        bars = ax.bar(x + (k - 0.5) * width, sub[metric], width * 0.92, color=MODEL_COLORS[model], label=model)
        for b, v in zip(bars, sub[metric]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=11, color=INK_2)
    n = groups_table.drop_duplicates("group").set_index("group").loc[groups, "n_reports"]
    ax.set_xticks(x, [f"{g}\n(n={c:,})" for g, c in zip(groups, n)])
    low = groups_table[metric].min()
    ax.set_ylim(max(0.4, low - 0.08), min(1.0, groups_table[metric].max() + 0.06))
    ax.set_ylabel("Macro ROC-AUC on test" if metric == "macro_auc" else "ANY_SERIOUS ROC-AUC on test")
    ax.set_title("Reports with rare/unseen symptoms vs. the rest")
    ax.legend(loc="upper right", ncol=2)
    ax.grid(axis="x", visible=False)
    return save(fig, name)


def plot_ablation(table):
    """table: DataFrame with columns name, val_macro_auc, test_macro_auc (plus the LogReg row)."""
    fig, ax = plt.subplots(figsize=(11, 5.6))
    y = np.arange(len(table))
    colors = [BLUE if n.startswith("LogReg") else ORANGE for n in table["name"]]
    ax.barh(y, table["test_macro_auc"], color=colors, height=0.6)
    for i, v in enumerate(table["test_macro_auc"]):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", color=INK_2, fontsize=11)
    ax.set_yticks(y, table["name"])
    ax.invert_yaxis()
    ax.set_xlim(max(0.4, table["test_macro_auc"].min() - 0.06), table["test_macro_auc"].max() + 0.03)
    ax.set_xlabel("Macro ROC-AUC on test")
    ax.set_title("What each input contributes (NN ablations vs. baseline)")
    ax.grid(axis="y", visible=False)
    return save(fig, "eval_ablation")


def plot_coefficients(positive, negative):
    items = positive[::-1] + negative[::-1]
    names = [n.replace("symptom: ", "").replace("cat__", "").replace("num__", "").replace("flags__", "")
             for n, _ in items]
    vals = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.barh(range(len(vals)), vals, color=[ORANGE if v > 0 else BLUE for v in vals], height=0.7)
    ax.set_yticks(range(len(vals)), names, fontsize=10)
    ax.axvline(0, color=GREY, linewidth=1)
    ax.set_xlabel("Logistic-regression coefficient (log-odds)")
    ax.set_title("ANY_SERIOUS: strongest LogReg coefficients\n(orange = raises risk, blue = lowers risk)")
    ax.grid(axis="y", visible=False)
    return save(fig, "eval_logreg_coefficients")
