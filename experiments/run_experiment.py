"""Run the full reproducible experiment.

Usage:
    python experiments/run_experiment.py
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import train_baseline
from src.data_generator import generate_cloud_intrusion_data
from src.evaluation import evaluate_classifier, make_results_table
from src.model import train_cost_aware_robust_model
from src.preprocessing import apply_evasion_shift, split_and_scale
from src.visualization import plot_metric_comparison


def main() -> None:
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    df = generate_cloud_intrusion_data(n_samples=5000, attack_rate=0.16, random_state=42)
    df.to_csv(output_dir / "synthetic_cloud_intrusion.csv", index=False)

    prepared = split_and_scale(df, test_size=0.3, random_state=42)

    baseline = train_baseline(prepared.X_train, prepared.y_train, random_state=42)
    robust = train_cost_aware_robust_model(
        prepared.X_train,
        prepared.y_train,
        prepared.feature_names,
        random_state=42,
    )

    X_evasion = apply_evasion_shift(prepared.X_test, prepared.feature_names, intensity=0.55)

    rows = [
        evaluate_classifier(baseline, prepared.X_test, prepared.y_test, "baseline_normal"),
        evaluate_classifier(robust, prepared.X_test, prepared.y_test, "cost_aware_robust_normal"),
        evaluate_classifier(baseline, X_evasion, prepared.y_test, "baseline_evasion"),
        evaluate_classifier(robust, X_evasion, prepared.y_test, "cost_aware_robust_evasion"),
    ]
    results = make_results_table(rows)
    results.to_csv(output_dir / "metrics.csv", index=False)
    plot_metric_comparison(results, output_dir / "metric_comparison.png")

    print("Experiment complete. Metrics:")
    print(results.to_string(index=False))
    print(f"\nOutputs written to: {output_dir}")


if __name__ == "__main__":
    main()
