# Limitations

- The data is synthetic and does not capture the full complexity of real cloud infrastructure logs.
- The evasion mechanism is simple and hand-designed. It is useful for controlled testing, not a substitute for adaptive adversarial evaluation.
- The project does not include distributed system deployment, streaming ingestion, or live alerting.
- The model does not handle privacy-preserving monitoring, tenant isolation policy enforcement, or compliance requirements.
- The expected-cost setting uses a fixed false-negative penalty. Real security teams may assign different costs based on asset criticality and operational capacity.
- Random forest feature importance is not a complete explanation of security causality.

# Future work

- Evaluate on public intrusion or cloud telemetry datasets when available.
- Add drift detection for changing workload behavior.
- Compare against calibrated probabilistic thresholding.
- Add more attack families and evasion strategies.
- Study latency and resource overhead for lightweight deployment.
- Add ablation studies separating class weighting from evasion augmentation.
