"""tests/test_annotator_metrics.py"""
import json
import os
import tempfile
import pytest
from qualityradar.annotator_metrics import AnnotatorMetrics, AnnotationRecord


GOLD = [
    {"task_id": "t001", "label": "correct"},
    {"task_id": "t002", "label": "incorrect"},
    {"task_id": "t003", "label": "correct"},
    {"task_id": "t004", "label": "correct"},
    {"task_id": "t005", "label": "incorrect"},
    {"task_id": "t006", "label": "correct"},
    {"task_id": "t007", "label": "correct"},
    {"task_id": "t008", "label": "incorrect"},
    {"task_id": "t009", "label": "correct"},
    {"task_id": "t010", "label": "correct"},
]


@pytest.fixture
def gold_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(GOLD, f)
        return f.name


def make_record(annotator_id, task_id, label, confidence=None):
    return AnnotationRecord(
        annotation_id=f"{annotator_id}-{task_id}",
        annotator_id=annotator_id,
        task_id=task_id,
        label=label,
        confidence=confidence,
    )


def test_perfect_annotator(gold_file):
    records = [make_record("ann_a", g["task_id"], g["label"]) for g in GOLD]
    metrics = AnnotatorMetrics(gold_label_path=gold_file)
    report = metrics.evaluate_batch(records, batch_id="test")
    scores = {s.annotator_id: s for s in report.annotator_scores}
    assert scores["ann_a"].f1 == pytest.approx(1.0, abs=0.01)
    assert scores["ann_a"].accuracy == pytest.approx(1.0, abs=0.01)
    os.unlink(gold_file)


def test_worst_annotator(gold_file):
    # Always wrong
    records = [
        make_record("ann_bad", g["task_id"], "incorrect" if g["label"] == "correct" else "correct")
        for g in GOLD
    ]
    metrics = AnnotatorMetrics(gold_label_path=gold_file)
    report = metrics.evaluate_batch(records, batch_id="test")
    scores = {s.annotator_id: s for s in report.annotator_scores}
    assert scores["ann_bad"].f1 < 0.5
    os.unlink(gold_file)


def test_multiple_annotators(gold_file):
    records = []
    for g in GOLD:
        records.append(make_record("ann_good", g["task_id"], g["label"]))
        records.append(make_record("ann_bad",  g["task_id"],
                                   "incorrect" if g["label"] == "correct" else "correct"))
    metrics = AnnotatorMetrics(gold_label_path=gold_file)
    report = metrics.evaluate_batch(records, batch_id="test")
    assert report.n_annotators == 2
    assert len(report.annotator_scores) == 2
    os.unlink(gold_file)


def test_sla_threshold_detects_low_performer(gold_file):
    records = [
        make_record("ann_poor", g["task_id"],
                    g["label"] if i % 3 != 0 else ("incorrect" if g["label"] == "correct" else "correct"))
        for i, g in enumerate(GOLD)
    ]
    metrics = AnnotatorMetrics(gold_label_path=gold_file, sla_threshold=0.99)
    report = metrics.evaluate_batch(records, batch_id="test")
    assert "ann_poor" in report.low_performers
    os.unlink(gold_file)


def test_annotator_grade_a(gold_file):
    records = [make_record("ann_a", g["task_id"], g["label"]) for g in GOLD]
    metrics = AnnotatorMetrics(gold_label_path=gold_file)
    report = metrics.evaluate_batch(records)
    scores = {s.annotator_id: s for s in report.annotator_scores}
    assert scores["ann_a"].grade() == "A"
    os.unlink(gold_file)


def test_kappa_perfect_agreement(gold_file):
    records = [make_record("ann_a", g["task_id"], g["label"]) for g in GOLD]
    metrics = AnnotatorMetrics(gold_label_path=gold_file)
    report = metrics.evaluate_batch(records)
    scores = {s.annotator_id: s for s in report.annotator_scores}
    assert scores["ann_a"].kappa == pytest.approx(1.0, abs=0.01)
    os.unlink(gold_file)
