"""tests/test_meta_audit.py"""
import json
import os
import tempfile
import pytest
from qualityradar.annotator_metrics import AnnotationRecord
from qualityradar.meta_audit import MetaAuditor


GOLD = [
    {"task_id": f"t{i:03d}", "label": "correct" if i % 3 != 0 else "incorrect", "category": "ml"}
    for i in range(1, 31)
]


@pytest.fixture
def gold_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(GOLD, f)
        return f.name


def make_records(annotator_id, accuracy=0.9):
    import random
    rng = random.Random(42)
    records = []
    for g in GOLD:
        label = g["label"] if rng.random() < accuracy else (
            "incorrect" if g["label"] == "correct" else "correct"
        )
        records.append(AnnotationRecord(
            annotation_id=f"{annotator_id}-{g['task_id']}",
            annotator_id=annotator_id,
            task_id=g["task_id"],
            label=label,
            confidence=round(rng.uniform(0.7, 1.0), 2),
        ))
    return records


def test_score_annotators_returns_profiles(gold_file):
    auditor = MetaAuditor(gold_label_path=gold_file, min_tasks_for_profile=5)
    records = make_records("ann_a", 0.9) + make_records("ann_b", 0.7)
    profiles = auditor.score_annotators(records)
    assert len(profiles) == 2
    ids = [p.annotator_id for p in profiles]
    assert "ann_a" in ids and "ann_b" in ids
    os.unlink(gold_file)


def test_profiles_sorted_by_reliability(gold_file):
    auditor = MetaAuditor(gold_label_path=gold_file, min_tasks_for_profile=5)
    records = make_records("ann_good", 0.95) + make_records("ann_bad", 0.60)
    profiles = auditor.score_annotators(records)
    assert profiles[0].reliability_score >= profiles[-1].reliability_score
    os.unlink(gold_file)


def test_route_top_k(gold_file):
    auditor = MetaAuditor(gold_label_path=gold_file, min_tasks_for_profile=5)
    records = make_records("ann_a", 0.9) + make_records("ann_b", 0.75) + make_records("ann_c", 0.85)
    profiles = auditor.score_annotators(records)
    tasks = [{"task_id": "new-001", "category": "ml", "ambiguity_score": 0.5}]
    decisions = auditor.route_tasks(tasks, profiles, strategy="top_k", k=2)
    assert len(decisions) == 1
    assert len(decisions[0].assigned_annotators) == 2
    os.unlink(gold_file)


def test_route_high_ambiguity_gets_extra_annotator(gold_file):
    auditor = MetaAuditor(gold_label_path=gold_file, min_tasks_for_profile=5)
    records = (make_records("ann_a", 0.9) + make_records("ann_b", 0.85) +
               make_records("ann_c", 0.80) + make_records("ann_d", 0.75))
    profiles = auditor.score_annotators(records)
    tasks = [{"task_id": "hard-001", "category": "ml", "ambiguity_score": 0.9}]
    decisions = auditor.route_tasks(tasks, profiles, strategy="top_k", k=2)
    # High ambiguity -> k+1 = 3 annotators
    assert len(decisions[0].assigned_annotators) == 3
    os.unlink(gold_file)


def test_generate_report(gold_file):
    auditor = MetaAuditor(gold_label_path=gold_file, min_tasks_for_profile=5)
    records = make_records("ann_a", 0.9) + make_records("ann_b", 0.7)
    profiles = auditor.score_annotators(records)
    report = auditor.generate_report(profiles, n_tasks_audited=60)
    assert report.n_annotators == 2
    assert report.n_tasks_audited == 60
    assert 0.0 <= report.team_mean_f1 <= 1.0
    os.unlink(gold_file)
