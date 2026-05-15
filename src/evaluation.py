"""Evaluation metrics for the research prototype."""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def evaluate_classifier(model, X_test, y_test, name: str, false_negative_cost: float = 5.0) -> dict:
    """Evaluate a classifier with standard and cost-sensitive metrics."""
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    else:
        y_score = y_pred

    false_negatives = ((y_test == 1) & (y_pred == 0)).sum()
    false_positives = ((y_test == 0) & (y_pred == 1)).sum()
    expected_cost = false_negative_cost * false_negatives + false_positives

    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_score),
        "false_negatives": int(false_negatives),
        "false_positives": int(false_positives),
        "expected_cost": float(expected_cost),
    }


def make_results_table(rows: list[dict]) -> pd.DataFrame:
    """Return a rounded results dataframe."""
    df = pd.DataFrame(rows)
    metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "expected_cost"]
    df[metric_cols] = df[metric_cols].round(4)
    return df
