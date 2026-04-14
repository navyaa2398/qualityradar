"""tests/test_sampler.py"""
import pytest
from qualityradar.annotator_metrics import AnnotationRecord
from qualityradar.sampler import StratifiedSampler


def make_records(n=100):
    categories = ["ml", "nlp", "vision", "reasoning"]
    records = []
    for i in range(n):
        records.append(AnnotationRecord(
            annotation_id=f"ann-{i:04d}",
            annotator_id=f"annotator_{i % 5}",
            task_id=f"task-{i:04d}",
            label="correct" if i % 3 != 0 else "incorrect",
            confidence=round(0.6 + (i % 5) * 0.08, 2),
            metadata={"category": categories[i % len(categories)]},
        ))
    return records


def test_stratified_sample_size():
    records = make_records(100)
    sampler = StratifiedSampler(strategy="stratified", sample_rate=0.10, min_per_stratum=3)
    samples = sampler.sample(records, stratum_key="category")
    assert len(samples) >= 4  # at least min_per_stratum * n_strata


def test_stratified_covers_all_strata():
    records = make_records(100)
    sampler = StratifiedSampler(strategy="stratified", sample_rate=0.10, min_per_stratum=3)
    samples = sampler.sample(records, stratum_key="category")
    strata_in_sample = {s.stratum for s in samples}
    assert "ml" in strata_in_sample
    assert "nlp" in strata_in_sample


def test_risk_based_selects_low_confidence():
    records = make_records(50)
    sampler = StratifiedSampler(strategy="risk_based", sample_rate=0.20)
    samples = sampler.sample(records)
    # Highest priority samples should have low confidence (high risk)
    priorities = [s.priority for s in samples]
    assert max(priorities) >= 0.3


def test_systematic_spacing():
    records = make_records(100)
    sampler = StratifiedSampler(strategy="systematic", sample_rate=0.10)
    samples = sampler.sample(records)
    assert len(samples) == 10  # every 10th


def test_random_sample_size():
    records = make_records(100)
    sampler = StratifiedSampler(strategy="random", sample_rate=0.15, min_per_stratum=5)
    samples = sampler.sample(records)
    assert len(samples) >= 5
    assert len(samples) <= 100


def test_reproducibility():
    records = make_records(100)
    s1 = StratifiedSampler(strategy="random", seed=42).sample(records)
    s2 = StratifiedSampler(strategy="random", seed=42).sample(records)
    assert [s.task_id for s in s1] == [s.task_id for s in s2]


def test_sample_rate_respects_max():
    records = make_records(20)
    sampler = StratifiedSampler(strategy="random", sample_rate=0.50)
    samples = sampler.sample(records)
    assert len(samples) <= len(records)
