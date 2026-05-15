"""Preprocessing utilities for reproducible experiments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data_generator import FEATURES


@dataclass
class PreparedData:
    """Container for train/test arrays and fitted scaler."""

    X_train: object
    X_test: object
    y_train: object
    y_test: object
    scaler: StandardScaler
    feature_names: list[str]


def split_and_scale(
    df: pd.DataFrame,
    test_size: float = 0.3,
    random_state: int = 42,
) -> PreparedData:
    """Split a dataframe and standardize feature values."""
    X = df[FEATURES].copy()
    y = df["label"].astype(int).copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return PreparedData(
        X_train=X_train_scaled,
        X_test=X_test_scaled,
        y_train=y_train.to_numpy(),
        y_test=y_test.to_numpy(),
        scaler=scaler,
        feature_names=FEATURES,
    )


def apply_evasion_shift(X, feature_names: list[str], intensity: float = 0.5):
    """Apply a simple test-time evasion perturbation to scaled data.

    The perturbation lowers the scaled values of features that are often strong
    attack indicators. This is intentionally simple and transparent, not a full
    adversarial-ML attack implementation.
    """
    X_shifted = X.copy()
    target_features = ["failed_auth_rate", "privileged_call_rate", "conn_rate", "cpu_spike_rate"]
    for name in target_features:
        idx = feature_names.index(name)
        X_shifted[:, idx] -= intensity
    return X_shifted
