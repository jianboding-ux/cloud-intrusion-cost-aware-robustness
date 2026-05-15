"""Improved cost-aware robust model."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier


def augment_with_evasion(X_train, y_train, feature_names: list[str], random_state: int = 42):
    """Create light adversarial-style augmentations for attack samples.

    Attack samples are duplicated with reduced obvious indicators. This makes
    the classifier less dependent on only the easiest-to-hide features.
    """
    rng = np.random.default_rng(random_state)
    attack_idx = np.where(y_train == 1)[0]
    X_attack = X_train[attack_idx].copy()
    y_attack = y_train[attack_idx].copy()

    for feature in ["failed_auth_rate", "privileged_call_rate", "conn_rate", "cpu_spike_rate"]:
        idx = feature_names.index(feature)
        X_attack[:, idx] -= rng.uniform(0.2, 0.8, size=X_attack.shape[0])

    # Add mild noise to non-security workload features so the augmentation is
    # not a deterministic copy.
    noise = rng.normal(0, 0.04, size=X_attack.shape)
    X_attack = X_attack + noise

    X_aug = np.vstack([X_train, X_attack])
    y_aug = np.concatenate([y_train, y_attack])
    return X_aug, y_aug


def train_cost_aware_robust_model(
    X_train,
    y_train,
    feature_names: list[str],
    random_state: int = 42,
) -> RandomForestClassifier:
    """Train an improved classifier with class cost and evasion augmentation."""
    X_aug, y_aug = augment_with_evasion(X_train, y_train, feature_names, random_state)
    clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        min_samples_leaf=4,
        class_weight={0: 1.0, 1: 3.0},
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_aug, y_aug)
    return clf
