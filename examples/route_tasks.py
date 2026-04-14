"""
examples/route_tasks.py

Build annotator profiles from audit history and route incoming
high-ambiguity tasks to the most reliable annotators.

Usage:
    python examples/route_tasks.py
"""

import json
import random
from qualityradar.annotator_metrics import AnnotationRecord
from qualityradar.meta_audit import MetaAuditor

GOLD_PATH = "tests/fixtures/gold_labels.json"

with open(GOLD_PATH) as f:
    gold = json.load(f)

# Simulate 5 annotators with different quality levels
annotator_accuracies = {
    "ann_alice": 0.95,
    "ann_bob":   0.82,
    "ann_carol": 0.90,
    "ann_dave":  0.70,
    "ann_eve":   0.88,
}

rng = random.Random(7)
records = []
for ann_id, accuracy in annotator_accuracies.items():
    for g in gold:
        label = g["label"] if rng.random() < accuracy else (
            "incorrect" if g["label"] == "correct" else "correct"
        )
        records.append(AnnotationRecord(
            annotation_id=f"{ann_id}-{g['task_id']}",
            annotator_id=ann_id,
            task_id=g["task_id"],
            label=label,
            confidence=round(rng.uniform(0.65, 0.98), 2),
        ))

auditor = MetaAuditor(gold_label_path=GOLD_PATH, min_tasks_for_profile=5)
profiles = auditor.score_annotators(records)

print("Annotator Profiles (sorted by reliability)")
print(f"{'Annotator':<15} {'F1':<8} {'Kappa':<8} {'Reliability':<12} {'Conf Offset'}")
print("-" * 55)
for p in profiles:
    print(f"{p.annotator_id:<15} {p.f1:.4f}  {p.kappa:.4f}  {p.reliability_score:.4f}      {p.confidence_offset:+.3f}")

# Route incoming tasks
incoming_tasks = [
    {"task_id": "new-001", "category": "ml",        "ambiguity_score": 0.3},
    {"task_id": "new-002", "category": "nlp",       "ambiguity_score": 0.8},
    {"task_id": "new-003", "category": "reasoning", "ambiguity_score": 0.95},
    {"task_id": "new-004", "category": "vision",    "ambiguity_score": 0.5},
]

print("\nTask Routing (strategy=top_k, k=2)")
print(f"{'Task':<12} {'Ambiguity':<12} {'Assigned Annotators'}")
print("-" * 55)
decisions = auditor.route_tasks(incoming_tasks, profiles, strategy="top_k", k=2)
for d in decisions:
    print(f"{d.task_id:<12} {d.ambiguity_score:<12.2f} {', '.join(d.assigned_annotators)}")
    print(f"             Reason: {d.reason}")

# Generate full meta-audit report
report = auditor.generate_report(profiles, n_tasks_audited=len(records))
print(f"\n{report.summary()}")
