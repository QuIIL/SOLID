"""Evaluation metrics of the paper (Section 3.5): accuracy (Acc, in %), macro F1-score (F1), one-vs-rest macro AUROC and
quadratic weighted kappa (kappa).

Classes that do not occur in the test labels (oncocytoma in TCGA-RCC) have no AUROC or F1 of their own, so both are
averaged over the classes present in the test set. Kappa is computed on the full rank scale 0..C-1, so the weight of
every error is its rank distance whatever the predictions contain.
"""
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score


def auroc(labels, probs):
    """One-vs-rest AUROC of every class present in `labels` (class probability against the rest), macro-averaged."""
    present = np.unique(labels)
    if len(present) < 2:
        return float('nan')
    if probs.shape[1] == 2:
        return float(roc_auc_score(labels == 1, probs[:, 1]))
    return float(np.mean([roc_auc_score(labels == c, probs[:, c]) for c in present]))


def compute_metrics(labels, probs):
    """labels [N] class indices in rank order, probs [N, C] predicted class probabilities."""
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    C = probs.shape[1]
    pred = probs.argmax(1)
    present = np.unique(labels)
    return {
        'auroc': auroc(labels, probs),
        'acc': 100.0 * float(accuracy_score(labels, pred)),
        'f1': float(f1_score(labels, pred, average='macro', labels=present, zero_division=0)),
        'kappa': float(cohen_kappa_score(labels, pred, weights='quadratic', labels=np.arange(C))),
        'n': int(len(labels)),
    }

