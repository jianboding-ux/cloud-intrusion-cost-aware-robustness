"""Basic smoke tests for the prototype."""
from __future__ import annotations

from src.baseline import train_baseline
from src.data_generator import FEATURES, generate_cloud_intrusion_data
from src.model import train_cost_aware_robust_model
from src.preprocessing import apply_evasion_shift, split_and_scale


def test_data_generator_shape_and_columns():
    df = generate_cloud_intrusion_data(n_samples=100, random_state=7)
    assert len(df) == 100
    for col in FEATURES + ["label", "evasion_strength"]:
        assert col in df.columns
    assert set(df["label"].unique()).issubset({0, 1})


def test_models_train_and_predict():
    df = generate_cloud_intrusion_data(n_samples=300, random_state=8)
    prepared = split_and_scale(df, random_state=8)
    baseline = train_baseline(prepared.X_train, prepared.y_train, random_state=8)
    robust = train_cost_aware_robust_model(
        prepared.X_train,
        prepared.y_train,
        prepared.feature_names,
        random_state=8,
    )
    assert len(baseline.predict(prepared.X_test)) == len(prepared.y_test)
    assert len(robust.predict(prepared.X_test)) == len(prepared.y_test)


def test_evasion_shift_preserves_shape():
    df = generate_cloud_intrusion_data(n_samples=200, random_state=9)
    prepared = split_and_scale(df, random_state=9)
    shifted = apply_evasion_shift(prepared.X_test, prepared.feature_names, intensity=0.4)
    assert shifted.shape == prepared.X_test.shape
