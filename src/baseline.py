"""Baselines.

1. Prior baseline: always predict each label's training frequency. Its ROC-AUC is 0.5 by
   definition; it shows what "no information" looks like.
2. One-hot + logistic regression: a binary bag-of-symptoms (symptoms seen >= 20 times in train)
   plus the tabular features, and one logistic regression per label (one-vs-rest).
"""
from collections import Counter

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from . import config
from .data import tabular_feature_names


# ======================================================================= symptom vocabulary
def symptom_train_counts(train):
    """How often each symptom appears in the TRAINING reports."""
    return Counter(s for lst in train["symptom_list"] for s in lst)


def build_symptom_vocab(train, min_freq=config.MIN_SYMPTOM_FREQ):
    """Symptoms that appear in at least `min_freq` training reports (fitted on train only)."""
    counts = symptom_train_counts(train)
    return sorted(s for s, n in counts.items() if n >= min_freq)


def symptom_bag(df, vocab):
    """Binary matrix: entry (i, j) = 1 if report i mentions vocabulary symptom j.
    Symptoms outside the vocabulary (rare or unseen) are simply ignored."""
    index = {s: j for j, s in enumerate(vocab)}
    rows, cols = [], []
    for i, lst in enumerate(df["symptom_list"]):
        for s in lst:
            if s in index:
                rows.append(i)
                cols.append(index[s])
    values = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(df), len(vocab)))


# ======================================================================= features
def build_features(df, vocab, tabular):
    """[bag-of-symptoms | one-hot gender & industry | scaled age, n_products, n_symptoms | flags]"""
    bag = symptom_bag(df, vocab)
    tab = sparse.csr_matrix(tabular.transform(df).astype(np.float32))
    return sparse.hstack([bag, tab]).tocsr()


def feature_names(vocab, tabular):
    return ["symptom: " + s for s in vocab] + tabular_feature_names(tabular)


# ======================================================================= models
class PriorBaseline:
    """Predicts the training frequency of every label for every report."""

    def fit(self, Y):
        self.prior = Y.mean(axis=0)
        return self

    def predict_proba(self, n_rows):
        return np.tile(self.prior, (n_rows, 1))


def fit_logreg(X_train, Y_train):
    """One logistic regression per label. class_weight='balanced' up-weights the rare positives
    so the model does not just learn to say 'no' to every rare outcome."""
    model = OneVsRestClassifier(
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=config.SEED),
        n_jobs=-1,
    )
    model.fit(X_train, Y_train)
    return model


def top_coefficients(model, names, label_index, k=15):
    """Largest positive and negative coefficients for one label."""
    coef = model.estimators_[label_index].coef_.ravel()
    order = np.argsort(coef)
    negative = [(names[i], coef[i]) for i in order[:k]]
    positive = [(names[i], coef[i]) for i in order[::-1][:k]]
    return positive, negative
