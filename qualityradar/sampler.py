"""
qualityradar/sampler.py

Stratified sampling engine for audit queue generation.
Supports proportional, risk-based, and systematic sampling strategies.
"""

from __future__ import annotations

import math
import random
import logging
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)

SamplingStrategy = Literal["stratified", "risk_based", "systematic", "random"]


@dataclass
class AuditSample:
    task_id: str
    annotator_id: str
    stratum: str
    priority: float         # 0-1, higher = more urgent to audit
    reason: str


class StratifiedSampler:
    """
    Generate an audit queue from annotation records using stratified sampling.

    Args:
        strategy: Sampling strategy
            - stratified: Sample proportionally from each stratum (category/annotator)
            - risk_based: Oversample high-risk strata (low-confidence, new annotators)
            - systematic: Every Nth annotation
            - random: Simple random sample
        sample_rate: Fraction of annotations to sample for audit (default 0.10 = 10%)
        min_per_stratum: Minimum samples per stratum regardless of size
        seed: Random seed for reproducibility
    """

    def __init__(
        self,
        strategy: SamplingStrategy = "stratified",
        sample_rate: float = 0.10,
        min_per_stratum: int = 5,
        seed: int = 42,
    ):
        self.strategy = strategy
        self.sample_rate = sample_rate
        self.min_per_stratum = min_per_stratum
        self._rng = random.Random(seed)

    def sample(self, records, stratum_key: str = "category") -> list[AuditSample]:
        """
        Generate an audit sample from annotation records.

        Args:
            records: List of AnnotationRecord objects
            stratum_key: Record metadata key to use for stratification

        Returns:
            List of AuditSample objects representing the audit queue
        """
        if self.strategy == "stratified":
            return self._stratified(records, stratum_key)
        elif self.strategy == "risk_based":
            return self._risk_based(records)
        elif self.strategy == "systematic":
            return self._systematic(records)
        else:
            return self._random(records)

    def _stratified(self, records, stratum_key: str) -> list[AuditSample]:
        from collections import defaultdict
        strata: dict[str, list] = defaultdict(list)
        for r in records:
            key = r.metadata.get(stratum_key, "unknown")
            strata[key].append(r)

        samples = []
        for stratum, stratum_records in strata.items():
            n = max(self.min_per_stratum, math.ceil(len(stratum_records) * self.sample_rate))
            n = min(n, len(stratum_records))
            selected = self._rng.sample(stratum_records, n)
            for r in selected:
                samples.append(AuditSample(
                    task_id=r.task_id,
                    annotator_id=r.annotator_id,
                    stratum=stratum,
                    priority=0.5,
                    reason=f"stratified sample from stratum '{stratum}'",
                ))

        logger.info(f"Stratified sampling: {len(samples)} audit tasks from {len(strata)} strata")
        return samples

    def _risk_based(self, records) -> list[AuditSample]:
        """Prioritize low-confidence annotations and annotations from new/low-performing annotators."""
        def risk_score(r):
            conf_risk = 1.0 - (r.confidence or 0.8)    # Low confidence = higher risk
            return conf_risk

        sorted_records = sorted(records, key=risk_score, reverse=True)
        n = max(self.min_per_stratum, math.ceil(len(records) * self.sample_rate))
        selected = sorted_records[:n]

        return [
            AuditSample(
                task_id=r.task_id,
                annotator_id=r.annotator_id,
                stratum="risk_based",
                priority=risk_score(r),
                reason=f"risk-based: confidence={r.confidence:.2f}" if r.confidence else "risk-based: no confidence",
            )
            for r in selected
        ]

    def _systematic(self, records) -> list[AuditSample]:
        interval = max(1, math.floor(1.0 / self.sample_rate))
        selected = records[::interval]
        return [
            AuditSample(
                task_id=r.task_id,
                annotator_id=r.annotator_id,
                stratum="systematic",
                priority=0.5,
                reason=f"systematic every {interval}th annotation",
            )
            for r in selected
        ]

    def _random(self, records) -> list[AuditSample]:
        n = max(self.min_per_stratum, math.ceil(len(records) * self.sample_rate))
        n = min(n, len(records))
        selected = self._rng.sample(records, n)
        return [
            AuditSample(
                task_id=r.task_id,
                annotator_id=r.annotator_id,
                stratum="random",
                priority=0.5,
                reason="random sample",
            )
            for r in selected
        ]
