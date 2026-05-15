"""Baseline model for intrusion detection."""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression


def train_baseline(X_train, y_train, random_state: int = 42) -> LogisticRegression:
    """Train a standard logistic regression classifier."""
    clf = LogisticRegression(max_iter=1000, random_state=random_state)
    clf.fit(X_train, y_train)
    return clf
