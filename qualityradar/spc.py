"""
qualityradar/spc.py

Statistical Process Control (SPC) for annotation quality monitoring.

Implements two control charts:
  - CUSUM  (Cumulative Sum)       — detects small, sustained quality shifts
  - EWMA   (Exponentially Weighted Moving Average) — detects sudden quality drops

Both charts raise an alarm when the monitored statistic exceeds a decision threshold,
enabling near-real-time detection of annotation quality degradation.

References:
    Montgomery, D.C., "Introduction to Statistical Quality Control" (8th ed.)
    Lucas & Saccucci, "Exponentially Weighted Moving Average Control Schemes" (Technometrics, 1990)
"""

from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field
from typing import Literal, Optional

logger = logging.getLogger(__name__)

SPCMethod = Literal["cusum", "ewma"]


@dataclass
class SPCObservation:
    batch_id: str
    value: float          # Quality metric for this batch (e.g. annotator F1, batch accuracy)
    statistic: float      # Current value of the control statistic (C+ or Z_t)
    alarm: bool           # True if statistic exceeds decision threshold
    signal: Optional[str] = None   # Human-readable description of the alarm
    lower_stat: Optional[float] = None  # CUSUM lower arm (C-)


@dataclass
class SPCReport:
    method: str
    n_batches: int
    n_alarms: int
    alarm_batch_ids: list[str]
    mean_quality: float
    observations: list[SPCObservation] = field(default_factory=list)

    def summary(self) -> str:
        rate = self.n_alarms / max(self.n_batches, 1)
        return (
            f"SPCReport [{self.method.upper()}]: {self.n_batches} batches, "
            f"{self.n_alarms} alarms ({rate*100:.1f}% alarm rate), "
            f"mean quality={self.mean_quality:.4f}"
        )


class SPCMonitor:
    """
    Online SPC monitor for annotation batch quality metrics.

    Maintains internal control chart state across sequential batch updates.
    Call .update() once per incoming batch. Call .reset() to restart monitoring.

    Args:
        method: "cusum" or "ewma"

        CUSUM parameters:
            k: Reference value — typically set to half the shift magnitude to detect.
               E.g., to detect a 0.1 drop in F1: k=0.05
            h: Decision interval — alarm when C+ or C- exceeds h.
               Typically tuned for ARL₀ ≈ 370 (false alarm once per 370 in-control batches)

        EWMA parameters:
            lambda_: Smoothing parameter in (0, 1].
               Small lambda_ (0.1-0.2) is more sensitive to small shifts.
            L: Control limit multiplier (typically 3.0 for 3-sigma equivalent)

        target_mean: Expected in-control mean quality. If None, estimated from first 10 batches.
        target_std:  Expected in-control std. If None, estimated from first 10 batches.
    """

    def __init__(
        self,
        method: SPCMethod = "cusum",
        k: float = 0.5,
        h: float = 5.0,
        lambda_: float = 0.2,
        L: float = 3.0,
        target_mean: Optional[float] = None,
        target_std: Optional[float] = None,
    ):
        self.method = method
        self.k = k
        self.h = h
        self.lambda_ = lambda_
        self.L = L
        self._target_mean = target_mean
        self._target_std = target_std

        # Control chart state
        self._cusum_pos = 0.0    # C+ upper arm
        self._cusum_neg = 0.0    # C- lower arm
        self._ewma_stat = None   # Z_t

        # Warm-up buffer for estimating mean/std if not provided
        self._warmup: list[float] = []
        self._warmup_n = 10
        self._warmed_up = target_mean is not None

        self._observations: list[SPCObservation] = []
        self._batch_count = 0

    @property
    def target_mean(self) -> Optional[float]:
        return self._target_mean

    @property
    def target_std(self) -> Optional[float]:
        return self._target_std

    def update(self, value: float, batch_id: Optional[str] = None) -> SPCObservation:
        """
        Update the control chart with a new batch quality observation.

        Args:
            value: Quality metric for this batch (e.g. F1 score, accuracy)
            batch_id: Optional identifier for this batch

        Returns:
            SPCObservation with current statistic and alarm status
        """
        self._batch_count += 1
        bid = batch_id or f"batch-{self._batch_count:04d}"

        # Warm-up phase: collect observations to estimate process mean/std
        if not self._warmed_up:
            self._warmup.append(value)
            if len(self._warmup) >= self._warmup_n:
                self._target_mean = sum(self._warmup) / len(self._warmup)
                var = sum((v - self._target_mean) ** 2 for v in self._warmup) / len(self._warmup)
                self._target_std = max(math.sqrt(var), 1e-6)
                self._ewma_stat = self._target_mean
                self._warmed_up = True
                logger.info(
                    f"SPC warm-up complete: mean={self._target_mean:.4f}, "
                    f"std={self._target_std:.4f}"
                )
            obs = SPCObservation(batch_id=bid, value=value, statistic=0.0, alarm=False,
                                 signal="warming up")
            self._observations.append(obs)
            return obs

        if self.method == "cusum":
            obs = self._update_cusum(value, bid)
        else:
            obs = self._update_ewma(value, bid)

        self._observations.append(obs)
        if obs.alarm:
            logger.warning(f"SPC ALARM — {obs.signal} (batch={bid}, value={value:.4f})")

        return obs

    def _update_cusum(self, value: float, batch_id: str) -> SPCObservation:
        """One-sided CUSUM: detects downward shift in quality (quality degradation)."""
        mu = self._target_mean
        sigma = self._target_std or 1.0

        # Standardize observation
        z = (value - mu) / sigma

        # Upper arm: detects decrease (quality below target)
        # We flip sign so C+ rises when quality drops
        self._cusum_pos = max(0.0, self._cusum_pos + (-z - self.k))
        self._cusum_neg = max(0.0, self._cusum_neg + (z - self.k))

        alarm_down = self._cusum_pos >= self.h
        alarm_up   = self._cusum_neg >= self.h
        alarm = alarm_down or alarm_up

        signal = None
        if alarm_down:
            signal = f"CUSUM detects sustained QUALITY DROP: C+={self._cusum_pos:.3f} >= h={self.h}"
        elif alarm_up:
            signal = f"CUSUM detects unexpected quality spike: C-={self._cusum_neg:.3f} >= h={self.h}"

        if alarm:
            # Reset after alarm (Shewhart reset rule)
            self._cusum_pos = 0.0
            self._cusum_neg = 0.0

        return SPCObservation(
            batch_id=batch_id,
            value=value,
            statistic=self._cusum_pos,
            lower_stat=self._cusum_neg,
            alarm=alarm,
            signal=signal,
        )

    def _update_ewma(self, value: float, batch_id: str) -> SPCObservation:
        """EWMA control chart."""
        mu = self._target_mean
        sigma = self._target_std or 1.0
        lam = self.lambda_

        if self._ewma_stat is None:
            self._ewma_stat = mu

        # Update EWMA statistic
        self._ewma_stat = lam * value + (1 - lam) * self._ewma_stat

        # Control limits tighten as t grows (steady-state approximation used here)
        ucl = mu + self.L * sigma * math.sqrt(lam / (2 - lam))
        lcl = mu - self.L * sigma * math.sqrt(lam / (2 - lam))

        alarm = self._ewma_stat < lcl or self._ewma_stat > ucl
        signal = None
        if self._ewma_stat < lcl:
            signal = f"EWMA detects quality DROP: Z={self._ewma_stat:.4f} < LCL={lcl:.4f}"
        elif self._ewma_stat > ucl:
            signal = f"EWMA detects unexpected quality spike: Z={self._ewma_stat:.4f} > UCL={ucl:.4f}"

        return SPCObservation(
            batch_id=batch_id,
            value=value,
            statistic=self._ewma_stat,
            alarm=alarm,
            signal=signal,
        )

    def reset(self) -> None:
        """Reset chart state. Retains learned mean/std."""
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0
        self._ewma_stat = self._target_mean
        self._batch_count = 0
        self._observations = []
        logger.info("SPC monitor reset.")

    def report(self) -> SPCReport:
        alarms = [o for o in self._observations if o.alarm]
        values = [o.value for o in self._observations if not o.signal == "warming up"]
        return SPCReport(
            method=self.method,
            n_batches=len(self._observations),
            n_alarms=len(alarms),
            alarm_batch_ids=[o.batch_id for o in alarms],
            mean_quality=sum(values) / max(len(values), 1),
            observations=self._observations,
        )
