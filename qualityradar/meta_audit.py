"""
qualityradar/meta_audit.py

Meta-audit module: evaluates auditor performance against gold-standard labels,
produces calibrated confidence scores per annotator, and routes high-ambiguity
tasks to the most reliable annotators.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

logger = logging.getLogger(__name__)

RoutingStrategy = Literal["top_k", "threshold", "round_robin_weighted"]


@dataclass
class AuditorProfile:
    annotator_id: str
    f1: float
    kappa: float
    calibration_score: float
    n_audited: int
    reliability_score: float    # Composite score used for routing
    confidence_offset: float    # Systematic over/under-confidence (positive = overconfident)
    high_error_categories: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "annotator_id": self.annotator_id,
            "f1": round(self.f1, 4),
            "kappa": round(self.kappa, 4),
            "calibration_score": round(self.calibration_score, 4),
            "n_audited": self.n_audited,
            "reliability_score": round(self.reliability_score, 4),
            "confidence_offset": round(self.confidence_offset, 4),
            "high_error_categories": self.high_error_categories,
        }


@dataclass
class RoutingDecision:
    task_id: str
    assigned_annotators: list[str]
    reason: str
    ambiguity_score: float


@dataclass
class MetaAuditReport:
    n_annotators: int
    n_tasks_audited: int
    team_mean_f1: float
    team_mean_kappa: float
    profiles: list[AuditorProfile]
    overall_label_accuracy_improvement: float  # vs. random routing baseline

    def summary(self) -> str:
        lines = [
            f"MetaAuditReport: {self.n_annotators} annotators, {self.n_tasks_audited} tasks audited",
            f"  Team mean F1:    {self.team_mean_f1:.4f}",
            f"  Team mean kappa: {self.team_mean_kappa:.4f}",
            f"  Accuracy improvement via routing: +{self.overall_label_accuracy_improvement*100:.1f}%",
            f"\n  {'Annotator':<20} {'F1':<8} {'Kappa':<8} {'Reliability':<12} {'Conf offset'}",
            "  " + "-" * 62,
        ]
        for p in sorted(self.profiles, key=lambda x: x.reliability_score, reverse=True):
            lines.append(
                f"  {p.annotator_id:<20} {p.f1:.4f}  {p.kappa:.4f}  "
                f"{p.reliability_score:.4f}      {p.confidence_offset:+.3f}"
            )
        return "\n".join(lines)


class MetaAuditor:
    """
    Meta-audit: evaluate auditor quality and route tasks to best annotators.

    Args:
        gold_label_path: Path to JSON gold label file [{task_id, label, category?}]
        min_tasks_for_profile: Minimum annotations required to compute a stable profile
    """

    def __init__(
        self,
        gold_label_path: str,
        min_tasks_for_profile: int = 10,
    ):
        self.gold_label_path = Path(gold_label_path)
        self.min_tasks = min_tasks_for_profile
        self._gold = self._load_gold()

    def _load_gold(self) -> dict[str, dict]:
        with open(self.gold_label_path) as f:
            data = json.load(f)
        gold = {}
        for item in data:
            gold[item["task_id"]] = item
        return gold

    def score_annotators(
        self,
        records,   # list[AnnotationRecord]
    ) -> list[AuditorProfile]:
        """
        Build an AuditorProfile for each annotator in the record set.

        Args:
            records: List of AnnotationRecord objects (from annotator_metrics module)

        Returns:
            List of AuditorProfile, sorted by reliability_score descending
        """
        from collections import defaultdict
        by_annotator = defaultdict(list)
        for r in records:
            by_annotator[r.annotator_id].append(r)

        profiles = []
        for annotator_id, ann_records in by_annotator.items():
            matched = [(r, self._gold[r.task_id]) for r in ann_records if r.task_id in self._gold]
            if len(matched) < self.min_tasks:
                logger.warning(f"Annotator {annotator_id} has only {len(matched)} matched tasks — skipping profile")
                continue

            profile = self._build_profile(annotator_id, matched)
            profiles.append(profile)

        profiles.sort(key=lambda p: p.reliability_score, reverse=True)
        logger.info(f"Built {len(profiles)} annotator profiles")
        return profiles

    def _build_profile(self, annotator_id: str, matched: list) -> AuditorProfile:
        predicted = [r.label for r, _ in matched]
        actual    = [g["label"] for _, g in matched]

        n = len(matched)
        accuracy = sum(p == a for p, a in zip(predicted, actual)) / n

        # F1 (binary: "correct" vs rest)
        tp = sum(1 for p, a in zip(predicted, actual) if p == "correct" and a == "correct")
        fp = sum(1 for p, a in zip(predicted, actual) if p == "correct" and a != "correct")
        fn = sum(1 for p, a in zip(predicted, actual) if p != "correct" and a == "correct")
        precision = tp / max(tp + fp, 1)
        recall    = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)

        # Kappa
        labels = list(set(predicted) | set(actual))
        p_agree = accuracy
        p_pred  = {l: predicted.count(l) / n for l in labels}
        p_gold  = {l: actual.count(l) / n for l in labels}
        p_chance = sum(p_pred.get(l, 0) * p_gold.get(l, 0) for l in labels)
        kappa = (p_agree - p_chance) / max(1 - p_chance, 1e-9)

        # Confidence offset
        confidences = [r.confidence for r, _ in matched if r.confidence is not None]
        is_correct  = [r.label == g["label"] for r, g in matched if r.confidence is not None]
        conf_offset = 0.0
        if confidences:
            conf_offset = sum(c - int(v) for c, v in zip(confidences, is_correct)) / len(confidences)
        calibration = 1.0 - sum((c - int(v)) ** 2 for c, v in zip(confidences, is_correct)) / max(len(confidences), 1)

        # Per-category error analysis
        category_errors: dict[str, list[bool]] = {}
        for r, gold in matched:
            cat = gold.get("category", "unknown")
            category_errors.setdefault(cat, []).append(r.label != gold["label"])
        high_error_cats = [
            cat for cat, errs in category_errors.items()
            if sum(errs) / max(len(errs), 1) > 0.25 and len(errs) >= 3
        ]

        # Composite reliability score (weighted combination)
        reliability = 0.5 * f1 + 0.3 * max(kappa, 0) + 0.2 * max(calibration, 0)

        return AuditorProfile(
            annotator_id=annotator_id,
            f1=round(f1, 4),
            kappa=round(kappa, 4),
            calibration_score=round(calibration, 4),
            n_audited=n,
            reliability_score=round(reliability, 4),
            confidence_offset=round(conf_offset, 4),
            high_error_categories=high_error_cats,
        )

    def route_tasks(
        self,
        tasks: list[dict],
        annotators: list[AuditorProfile],
        strategy: RoutingStrategy = "top_k",
        k: int = 3,
        threshold: float = 0.80,
    ) -> list[RoutingDecision]:
        """
        Route tasks to the most appropriate annotators.

        Args:
            tasks: List of task dicts with keys: task_id, text, category, ambiguity_score
            annotators: List of AuditorProfile objects (from score_annotators)
            strategy: Routing strategy
                - "top_k": assign each task to k highest-reliability annotators
                - "threshold": assign only annotators above reliability threshold
                - "round_robin_weighted": weighted round-robin by reliability score
            k: Number of annotators to assign per task (for top_k)
            threshold: Minimum reliability for threshold strategy

        Returns:
            List of RoutingDecision, one per task
        """
        decisions = []
        sorted_annotators = sorted(annotators, key=lambda a: a.reliability_score, reverse=True)

        for task in tasks:
            task_id     = task.get("task_id", "unknown")
            category    = task.get("category", "unknown")
            ambiguity   = float(task.get("ambiguity_score", 0.5))

            if strategy == "top_k":
                # For high-ambiguity tasks, use more annotators
                actual_k = k + 1 if ambiguity > 0.7 else k
                # Prefer annotators without high errors in this category
                preferred = [
                    a for a in sorted_annotators
                    if category not in a.high_error_categories
                ]
                pool = preferred if preferred else sorted_annotators
                assigned = [a.annotator_id for a in pool[:actual_k]]
                reason = f"top_{actual_k}_by_reliability (ambiguity={ambiguity:.2f})"

            elif strategy == "threshold":
                assigned = [
                    a.annotator_id for a in sorted_annotators
                    if a.reliability_score >= threshold
                ][:k]
                reason = f"threshold={threshold}"

            else:  # round_robin_weighted
                weights = [a.reliability_score for a in sorted_annotators]
                total_w = sum(weights)
                probs = [w / total_w for w in weights]
                # Deterministic weighted selection (top-k by weight)
                paired = sorted(zip(probs, [a.annotator_id for a in sorted_annotators]), reverse=True)
                assigned = [aid for _, aid in paired[:k]]
                reason = "round_robin_weighted"

            decisions.append(RoutingDecision(
                task_id=task_id,
                assigned_annotators=assigned,
                reason=reason,
                ambiguity_score=ambiguity,
            ))

        return decisions

    def generate_report(
        self,
        profiles: list[AuditorProfile],
        n_tasks_audited: int,
    ) -> MetaAuditReport:
        if not profiles:
            return MetaAuditReport(0, 0, 0.0, 0.0, [], 0.0)

        mean_f1    = sum(p.f1 for p in profiles) / len(profiles)
        mean_kappa = sum(p.kappa for p in profiles) / len(profiles)

        # Estimate accuracy improvement vs uniform random routing baseline
        best_f1    = max(p.f1 for p in profiles)
        baseline   = mean_f1
        improvement = max(0.0, best_f1 - baseline)

        return MetaAuditReport(
            n_annotators=len(profiles),
            n_tasks_audited=n_tasks_audited,
            team_mean_f1=round(mean_f1, 4),
            team_mean_kappa=round(mean_kappa, 4),
            profiles=profiles,
            overall_label_accuracy_improvement=round(improvement, 4),
        )
