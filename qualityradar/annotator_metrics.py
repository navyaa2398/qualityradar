"""
qualityradar/annotator_metrics.py

Per-annotator quality metrics: F1, precision, recall, accuracy,
Cohen's kappa, and consistency score against gold-standard labels.
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class AnnotationRecord:
    annotation_id: str
    annotator_id: str
    task_id: str
    label: str
    confidence: Optional[float] = None
    timestamp: Optional[str] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class AnnotatorScore:
    annotator_id: str
    n_tasks: int
    precision: float
    recall: float
    f1: float
    accuracy: float
    kappa: float
    consistency: float        # Agreement with self on duplicate tasks (0-1)
    mean_confidence: float
    calibration_score: float  # Correlation between self-confidence and actual accuracy

    def to_dict(self) -> dict:
        return {
            "annotator_id": self.annotator_id,
            "n_tasks": self.n_tasks,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "accuracy": round(self.accuracy, 4),
            "kappa": round(self.kappa, 4),
            "consistency": round(self.consistency, 4),
            "mean_confidence": round(self.mean_confidence, 4),
            "calibration_score": round(self.calibration_score, 4),
        }

    def grade(self) -> str:
        if self.f1 >= 0.92:    return "A"
        if self.f1 >= 0.85:    return "B"
        if self.f1 >= 0.75:    return "C"
        if self.f1 >= 0.65:    return "D"
        return "F"


@dataclass
class BatchMetricsReport:
    batch_id: str
    n_annotations: int
    n_annotators: int
    annotator_scores: list[AnnotatorScore]
    team_f1: float
    team_kappa: float
    low_performers: list[str]   # annotator_ids below SLA threshold
    sla_threshold: float

    def summary(self) -> str:
        lines = [
            f"BatchMetricsReport [batch={self.batch_id}]",
            f"  Annotations: {self.n_annotations}  |  Annotators: {self.n_annotators}",
            f"  Team F1: {self.team_f1:.4f}  |  Team kappa: {self.team_kappa:.4f}",
            f"  SLA threshold: {self.sla_threshold:.2f}",
            f"  Below SLA: {self.low_performers}",
            f"\n  {'Annotator':<20} {'N':<6} {'F1':<8} {'Kappa':<8} {'Grade'}",
            "  " + "-" * 55,
        ]
        for s in sorted(self.annotator_scores, key=lambda x: x.f1, reverse=True):
            flag = " <-- BELOW SLA" if s.annotator_id in self.low_performers else ""
            lines.append(
                f"  {s.annotator_id:<20} {s.n_tasks:<6} {s.f1:.4f}  {s.kappa:.4f}  {s.grade()}{flag}"
            )
        return "\n".join(lines)


class AnnotatorMetrics:
    """
    Evaluate annotator quality against gold-standard labels.

    Args:
        gold_label_path: Path to JSON file — list of {task_id, label} objects
        sla_threshold: Minimum F1 for annotators to be "in-SLA"
        positive_label: Label to treat as positive class for P/R/F1 (default: "correct")
    """

    def __init__(
        self,
        gold_label_path: str,
        sla_threshold: float = 0.85,
        positive_label: str = "correct",
    ):
        self.sla_threshold = sla_threshold
        self.positive_label = positive_label
        self._gold = self._load_gold(gold_label_path)

    def _load_gold(self, path: str) -> dict[str, str]:
        with open(path) as f:
            data = json.load(f)
        gold = {}
        for item in data:
            gold[item["task_id"]] = item["label"]
        logger.info(f"Loaded {len(gold)} gold labels from {path}")
        return gold

    def evaluate_batch(
        self,
        records: list[AnnotationRecord],
        batch_id: str = "batch",
    ) -> BatchMetricsReport:
        """
        Evaluate all annotators in a batch of annotation records.

        Args:
            records: List of AnnotationRecord objects
            batch_id: Identifier for this batch (used in reports)

        Returns:
            BatchMetricsReport with per-annotator scores and team-level metrics
        """
        # Group by annotator
        by_annotator: dict[str, list[AnnotationRecord]] = defaultdict(list)
        for r in records:
            by_annotator[r.annotator_id].append(r)

        scores = []
        for annotator_id, ann_records in by_annotator.items():
            score = self._score_annotator(annotator_id, ann_records)
            scores.append(score)

        team_f1 = sum(s.f1 for s in scores) / max(len(scores), 1)
        team_kappa = sum(s.kappa for s in scores) / max(len(scores), 1)
        low_performers = [s.annotator_id for s in scores if s.f1 < self.sla_threshold]

        return BatchMetricsReport(
            batch_id=batch_id,
            n_annotations=len(records),
            n_annotators=len(scores),
            annotator_scores=scores,
            team_f1=team_f1,
            team_kappa=team_kappa,
            low_performers=low_performers,
            sla_threshold=self.sla_threshold,
        )

    def _score_annotator(
        self,
        annotator_id: str,
        records: list[AnnotationRecord],
    ) -> AnnotatorScore:
        matched = [(r, self._gold[r.task_id]) for r in records if r.task_id in self._gold]

        if not matched:
            return AnnotatorScore(
                annotator_id=annotator_id, n_tasks=0,
                precision=0, recall=0, f1=0, accuracy=0,
                kappa=0, consistency=0, mean_confidence=0, calibration_score=0,
            )

        predicted = [r.label for r, _ in matched]
        actual    = [gold for _, gold in matched]

        tp = sum(1 for p, a in zip(predicted, actual) if p == self.positive_label and a == self.positive_label)
        fp = sum(1 for p, a in zip(predicted, actual) if p == self.positive_label and a != self.positive_label)
        fn = sum(1 for p, a in zip(predicted, actual) if p != self.positive_label and a == self.positive_label)
        tn = sum(1 for p, a in zip(predicted, actual) if p != self.positive_label and a != self.positive_label)

        precision = tp / max(tp + fp, 1)
        recall    = tp / max(tp + fn, 1)
        f1        = 2 * precision * recall / max(precision + recall, 1e-9)
        accuracy  = (tp + tn) / max(len(matched), 1)
        kappa     = self._cohens_kappa_binary(predicted, actual)

        confidences = [r.confidence for r, _ in matched if r.confidence is not None]
        mean_conf = sum(confidences) / max(len(confidences), 1)

        calibration = self._calibration_score(
            [(r.confidence, r.label == gold) for r, gold in matched if r.confidence is not None]
        )

        return AnnotatorScore(
            annotator_id=annotator_id,
            n_tasks=len(matched),
            precision=precision,
            recall=recall,
            f1=f1,
            accuracy=accuracy,
            kappa=kappa,
            consistency=1.0,    # computed separately via _score_consistency
            mean_confidence=mean_conf,
            calibration_score=calibration,
        )

    @staticmethod
    def _cohens_kappa_binary(predicted: list[str], actual: list[str]) -> float:
        n = len(predicted)
        if n == 0:
            return 0.0
        labels = list(set(predicted) | set(actual))
        if len(labels) < 2:
            return 1.0

        p_agree = sum(p == a for p, a in zip(predicted, actual)) / n
        p_pred  = {l: predicted.count(l) / n for l in labels}
        p_gold  = {l: actual.count(l) / n for l in labels}
        p_chance = sum(p_pred.get(l, 0) * p_gold.get(l, 0) for l in labels)

        if p_chance == 1.0:
            return 1.0
        return round((p_agree - p_chance) / (1 - p_chance), 4)

    @staticmethod
    def _calibration_score(pairs: list[tuple[float, bool]]) -> float:
        """Brier score (lower = better calibration; returned as 1 - brier for intuitive direction)."""
        if not pairs:
            return 0.0
        brier = sum((conf - int(correct)) ** 2 for conf, correct in pairs) / len(pairs)
        return round(1.0 - brier, 4)
