# Research Positioning

## Relation to the person's field

The project is aligned with a background that combines cloud platforms, intrusion detection, adversarial robustness, and practical systems concerns. The visible publication topics include resource isolation in multi-tenant cloud platforms, cold-start latency optimization for function-as-a-service systems, consensus mechanisms for geo-distributed data systems, and game-theoretic cost-sensitive adversarial training for robust cloud intrusion detection.

This prototype selects one narrow problem from that intersection: robust intrusion detection for cloud telemetry when suspicious indicators are partially suppressed.

## Practical relevance

Cloud monitoring environments often need to classify noisy telemetry under operational constraints. Intrusion detection is especially sensitive to false negatives, while cloud workloads can vary because of multi-tenancy, scaling behavior, and bursty resource use. A cost-aware robustness experiment is therefore a practical way to examine the tradeoff between missing attacks and creating extra alerts.

The project avoids presenting itself as a complete industry solution. Instead, it focuses on a reproducible technical experiment that can be run locally and inspected line by line.

## Technical implementation ability demonstrated

The repository demonstrates the ability to translate a research idea into code through:

- a synthetic data generator with documented assumptions;
- a baseline model and an improved method;
- controlled evasion-style test conditions;
- cost-sensitive evaluation metrics;
- reproducible experiment scripts;
- modular source files;
- documentation of methodology, limitations, and future work;
- basic automated tests.

The result is a compact prototype that reflects research judgment, experimental design, and clean Python implementation without exaggerating real-world deployment impact.
