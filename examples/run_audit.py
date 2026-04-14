"""
examples/run_audit.py

Run a full quality audit on a batch of annotation records.
Evaluates annotator F1/kappa, identifies SLA breaches, and fires alerts.

Usage:
    python examples/run_audit.py
"""

import json
from qualityradar.annotator_metrics import AnnotatorMetrics, AnnotationRecord
from qualityradar.sampler import StratifiedSampler
from qualityradar.alerting import AlertManager

# ── Load data ─────────────────────────────────────────────────────────────────
with open("tests/fixtures/sample_annotations.json") as f:
    raw = json.load(f)

records = [
    AnnotationRecord(
        annotation_id=r["annotation_id"],
        annotator_id=r["annotator_id"],
        task_id=r["task_id"],
        label=r["label"],
        confidence=r.get("confidence"),
        metadata=r.get("metadata", {}),
    )
    for r in raw
]

print(f"Loaded {len(records)} annotation records")

# ── Stratified sampling — generate audit queue ────────────────────────────────
sampler = StratifiedSampler(strategy="risk_based", sample_rate=0.50)
audit_queue = sampler.sample(records, stratum_key="category")
print(f"\nAudit queue: {len(audit_queue)} tasks selected")
for item in audit_queue[:5]:
    print(f"  [{item.task_id}] annotator={item.annotator_id} priority={item.priority:.2f} reason={item.reason}")

# ── Evaluate annotator quality ────────────────────────────────────────────────
metrics = AnnotatorMetrics(
    gold_label_path="tests/fixtures/gold_labels.json",
    sla_threshold=0.85,
)
report = metrics.evaluate_batch(records, batch_id="batch-demo-001")
print(f"\n{report.summary()}")

# ── Alert on SLA breaches ─────────────────────────────────────────────────────
alert_manager = AlertManager(
    sla_threshold=0.85,
    channels=["log"],
)
alerts = alert_manager.check_and_alert(report.annotator_scores)
if alerts:
    print(f"\nFired {len(alerts)} alert(s)")
else:
    print("\nAll annotators within SLA")
