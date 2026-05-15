"""Synthetic cloud intrusion dataset generator.

The generated data imitates a narrow cloud-security setting: short windows of
telemetry from multi-tenant cloud workloads. A small fraction of windows contain
evasion-like intrusion behavior where suspicious activity is partly hidden by
normal-looking traffic.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = [
    "cpu_mean",
    "cpu_spike_rate",
    "mem_mean",
    "net_in_mb",
    "net_out_mb",
    "conn_rate",
    "failed_auth_rate",
    "privileged_call_rate",
    "tenant_density",
    "cold_start_rate",
]


def generate_cloud_intrusion_data(
    n_samples: int = 5000,
    attack_rate: float = 0.16,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate synthetic telemetry and labels.

    Parameters
    ----------
    n_samples:
        Number of telemetry windows to generate.
    attack_rate:
        Approximate proportion of attack windows.
    random_state:
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Feature columns, a binary ``label`` column, and an ``evasion_strength``
        column used only for analysis and controlled perturbation experiments.
    """
    rng = np.random.default_rng(random_state)
    y = rng.binomial(1, attack_rate, n_samples)

    tenant_density = rng.integers(1, 18, n_samples)
    cold_start_rate = rng.beta(1.4, 8.0, n_samples)

    # Normal workload behavior.
    cpu_mean = rng.normal(42 + 0.9 * tenant_density, 8.0, n_samples)
    cpu_spike_rate = rng.beta(2.0, 9.0, n_samples)
    mem_mean = rng.normal(48 + 0.5 * tenant_density, 7.5, n_samples)
    net_in_mb = rng.lognormal(mean=2.3, sigma=0.45, size=n_samples)
    net_out_mb = rng.lognormal(mean=2.0, sigma=0.5, size=n_samples)
    conn_rate = rng.poisson(18 + tenant_density * 1.2, n_samples).astype(float)
    failed_auth_rate = rng.poisson(1.2, n_samples).astype(float)
    privileged_call_rate = rng.poisson(0.7, n_samples).astype(float)

    # Attack behavior: network, auth, and privilege features increase, but some
    # attacks use evasion to reduce obvious indicators.
    evasion_strength = np.where(y == 1, rng.beta(2.0, 3.0, n_samples), 0.0)
    attack_boost = y * (1.0 - 0.55 * evasion_strength)

    net_in_mb += attack_boost * rng.lognormal(mean=2.0, sigma=0.35, size=n_samples)
    net_out_mb += attack_boost * rng.lognormal(mean=1.8, sigma=0.35, size=n_samples)
    conn_rate += y * rng.poisson(20 * (1.0 - 0.45 * evasion_strength), n_samples)
    failed_auth_rate += y * rng.poisson(8 * (1.0 - 0.65 * evasion_strength), n_samples)
    privileged_call_rate += y * rng.poisson(5 * (1.0 - 0.35 * evasion_strength), n_samples)
    cpu_spike_rate += y * rng.beta(2.0, 5.0, n_samples) * (1.0 - 0.40 * evasion_strength)
    cold_start_rate += y * rng.beta(1.5, 7.0, n_samples) * 0.3

    df = pd.DataFrame(
        {
            "cpu_mean": np.clip(cpu_mean, 0, 100),
            "cpu_spike_rate": np.clip(cpu_spike_rate, 0, 1),
            "mem_mean": np.clip(mem_mean, 0, 100),
            "net_in_mb": net_in_mb,
            "net_out_mb": net_out_mb,
            "conn_rate": conn_rate,
            "failed_auth_rate": failed_auth_rate,
            "privileged_call_rate": privileged_call_rate,
            "tenant_density": tenant_density,
            "cold_start_rate": np.clip(cold_start_rate, 0, 1),
            "evasion_strength": evasion_strength,
            "label": y,
        }
    )
    return df


def save_dataset(output_path: str | Path, **kwargs) -> Path:
    """Generate and save a dataset as CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_cloud_intrusion_data(**kwargs)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    save_dataset("data/synthetic_cloud_intrusion.csv")
    print("Saved data/synthetic_cloud_intrusion.csv")
