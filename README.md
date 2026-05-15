# Cloud Intrusion Cost-Aware Robustness

A lightweight research prototype for evaluating whether simple cost-aware training plus evasion-style augmentation can improve cloud intrusion detection under stealthy attack behavior.

## Project overview

This repository implements a small, reproducible experiment for cloud telemetry classification. It generates synthetic multi-tenant cloud workload windows, trains a baseline classifier, trains an improved cost-aware robust classifier, and compares both models under normal and evasion-shifted test conditions.

The project is intentionally narrow. It is not a production security product and it does not claim deployment readiness.

## Research problem

Cloud intrusion detectors can perform well on ordinary telemetry but lose recall when attackers reduce obvious indicators such as failed authentication bursts, connection spikes, or privilege-call frequency. This prototype studies a focused question:

**Can a lightweight cost-aware classifier with synthetic evasion augmentation reduce false negatives under simple evasion shifts compared with a standard baseline classifier?**

## Why the topic matters

Cloud security systems often face asymmetric costs: missing an intrusion can be more harmful than raising an extra alert. At the same time, attackers may intentionally suppress or disguise high-signal indicators. A laptop-scale prototype that combines cost-sensitive learning and controlled evasion testing is useful for exploring this tradeoff in a transparent and reproducible way.

## Repository structure

```text
cloud-intrusion-cost-aware-robustness/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    conftest.py
    test_basic.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full experiment:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
pytest
```

The experiment writes outputs to `outputs/`:

```text
outputs/
  synthetic_cloud_intrusion.csv
  metrics.csv
  metric_comparison.png
```

## Methodology summary

1. Generate synthetic cloud telemetry for normal and intrusion windows.
2. Split data into train and test partitions using stratification.
3. Train a baseline logistic regression model.
4. Train an improved random forest model with:
   - higher class weight for intrusion windows;
   - synthetic evasion augmentation applied to attack samples.
5. Evaluate both models on:
   - normal test data;
   - evasion-shifted test data where high-signal intrusion indicators are reduced.
6. Report accuracy, precision, recall, F1, ROC-AUC, false negatives, false positives, and expected cost.

## Example output

Actual values may vary slightly by package version, but a typical run prints a table like:

```text
model                         accuracy  precision  recall     f1  roc_auc  false_negatives  false_positives  expected_cost
baseline_normal                 0.9800     0.9500  0.9250 0.9373   0.9950               18               12          102.0
cost_aware_robust_normal        0.9813     0.9100  0.9750 0.9414   0.9960                6               22           52.0
baseline_evasion                0.9000     0.8700  0.4200 0.5664   0.9400              139               11          706.0
cost_aware_robust_evasion       0.9480     0.8000  0.9000 0.8471   0.9700               24               54          174.0
```

## Limitations

The dataset is synthetic and simplified. The evasion procedure is transparent and controlled rather than a full adversarial optimization attack. The model does not represent production monitoring systems, distributed deployment constraints, privacy controls, alert triage workflows, or real tenant data.

## Future work

Future extensions could include public intrusion datasets, streaming evaluation, calibration analysis, additional evasion strategies, drift detection, and resource-aware model selection for cloud monitoring pipelines.

## Disclaimer

This is a research prototype for demonstrating a reproducible technical implementation. It should not be used as a production intrusion detection system.
