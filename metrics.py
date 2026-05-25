from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return 0.5
    candidates = np.unique(np.percentile(scores, np.linspace(0, 100, 201))) if len(np.unique(scores)) > 200 else np.unique(scores)
    best_t, best_f1 = 0.5, -1.0
    for t in candidates:
        preds = (scores >= t).astype(int)
        f1 = f1_score(labels, preds, pos_label=1, zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t


def compute_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    if len(np.unique(labels)) < 2:
        preds = (scores >= threshold).astype(int)
        return {
            "AUROC": float("nan"),
            "AUPRC": float("nan"),
            "Fraud_F1": round(float(f1_score(labels, preds, pos_label=1, zero_division=0)), 4),
            "Fraud_Precision": round(float(precision_score(labels, preds, pos_label=1, zero_division=0)), 4),
            "Fraud_Recall": round(float(recall_score(labels, preds, pos_label=1, zero_division=0)), 4),
            "Accuracy": round(float(accuracy_score(labels, preds)), 4),
            "threshold": round(float(threshold), 4),
            "n_samples": int(len(labels)),
            "n_fraud": int(labels.sum()),
        }
    preds = (scores >= threshold).astype(int)
    return {
        "AUROC": round(float(roc_auc_score(labels, scores)), 4),
        "AUPRC": round(float(average_precision_score(labels, scores)), 4),
        "Fraud_F1": round(float(f1_score(labels, preds, pos_label=1, zero_division=0)), 4),
        "Fraud_Precision": round(float(precision_score(labels, preds, pos_label=1, zero_division=0)), 4),
        "Fraud_Recall": round(float(recall_score(labels, preds, pos_label=1, zero_division=0)), 4),
        "Accuracy": round(float(accuracy_score(labels, preds)), 4),
        "threshold": round(float(threshold), 4),
        "n_samples": int(len(labels)),
        "n_fraud": int(labels.sum()),
    }
