"""Visualization helpers."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_comparison(results: pd.DataFrame, output_path: str | Path) -> Path:
    """Plot f1, recall, and expected cost for normal and evasion settings."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = results.set_index("model")[["recall", "f1", "expected_cost"]]
    ax = plot_df.plot(kind="bar", figsize=(9, 5))
    ax.set_title("Baseline vs. Cost-Aware Robust Model")
    ax.set_ylabel("Metric value / cost")
    ax.set_xlabel("Evaluation condition")
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path
