"""
qualityradar/alerting.py

SLA breach detection and alert dispatch.
Supports Slack webhook and email channels.
"""

from __future__ import annotations

import json
import logging
import smtplib
import urllib.request
from dataclasses import dataclass, field
from email.mime.text import MIMEText
from typing import Literal, Optional

logger = logging.getLogger(__name__)

AlertChannel = Literal["slack", "email", "log"]


@dataclass
class Alert:
    level: str          # "warning" | "critical"
    annotator_id: Optional[str]
    metric: str
    value: float
    threshold: float
    message: str
    batch_id: Optional[str] = None


class AlertManager:
    """
    Monitor annotator metrics and dispatch alerts on SLA breaches.

    Args:
        sla_threshold: Minimum acceptable F1 score (default 0.85)
        critical_threshold: F1 below which alert is escalated to critical (default 0.70)
        channels: List of alert channels to use
        slack_webhook_url: Slack incoming webhook URL (required if "slack" in channels)
        email_config: Dict with keys: smtp_host, smtp_port, from_addr, to_addrs, password
    """

    def __init__(
        self,
        sla_threshold: float = 0.85,
        critical_threshold: float = 0.70,
        channels: list[AlertChannel] = None,
        slack_webhook_url: Optional[str] = None,
        email_config: Optional[dict] = None,
    ):
        self.sla_threshold = sla_threshold
        self.critical_threshold = critical_threshold
        self.channels = channels or ["log"]
        self.slack_webhook_url = slack_webhook_url
        self.email_config = email_config or {}
        self._alert_history: list[Alert] = []

    def check_and_alert(self, annotator_scores) -> list[Alert]:
        """
        Check annotator scores against SLA thresholds and fire alerts.

        Args:
            annotator_scores: List of AnnotatorScore objects

        Returns:
            List of Alert objects that were triggered
        """
        triggered = []
        for score in annotator_scores:
            if score.f1 < self.sla_threshold:
                level = "critical" if score.f1 < self.critical_threshold else "warning"
                alert = Alert(
                    level=level,
                    annotator_id=score.annotator_id,
                    metric="f1",
                    value=score.f1,
                    threshold=self.sla_threshold,
                    message=(
                        f"[{level.upper()}] Annotator '{score.annotator_id}' F1={score.f1:.4f} "
                        f"is below SLA threshold {self.sla_threshold:.2f}. "
                        f"Grade: {score.grade()}. Tasks audited: {score.n_tasks}."
                    ),
                )
                self._dispatch(alert)
                triggered.append(alert)
                self._alert_history.append(alert)

        return triggered

    def check_spc_alarm(self, spc_observation, batch_id: Optional[str] = None) -> Optional[Alert]:
        """Fire an alert when the SPC monitor raises an alarm."""
        if not spc_observation.alarm:
            return None

        alert = Alert(
            level="critical",
            annotator_id=None,
            metric="batch_quality_spc",
            value=spc_observation.value,
            threshold=0.0,
            message=f"[CRITICAL] SPC ALARM — {spc_observation.signal}",
            batch_id=batch_id or spc_observation.batch_id,
        )
        self._dispatch(alert)
        self._alert_history.append(alert)
        return alert

    def _dispatch(self, alert: Alert) -> None:
        for channel in self.channels:
            try:
                if channel == "log":
                    self._dispatch_log(alert)
                elif channel == "slack":
                    self._dispatch_slack(alert)
                elif channel == "email":
                    self._dispatch_email(alert)
            except Exception as e:
                logger.error(f"Failed to dispatch alert via {channel}: {e}")

    def _dispatch_log(self, alert: Alert) -> None:
        level = logging.CRITICAL if alert.level == "critical" else logging.WARNING
        logger.log(level, f"QUALITYRADAR ALERT: {alert.message}")

    def _dispatch_slack(self, alert: Alert) -> None:
        if not self.slack_webhook_url:
            logger.warning("Slack webhook URL not configured — skipping Slack alert")
            return
        emoji = ":rotating_light:" if alert.level == "critical" else ":warning:"
        payload = json.dumps({"text": f"{emoji} *QualityRadar Alert*\n{alert.message}"}).encode()
        req = urllib.request.Request(
            self.slack_webhook_url,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            logger.info(f"Slack alert sent: HTTP {resp.status}")

    def _dispatch_email(self, alert: Alert) -> None:
        cfg = self.email_config
        if not cfg.get("smtp_host"):
            logger.warning("Email config not set — skipping email alert")
            return
        msg = MIMEText(alert.message)
        msg["Subject"] = f"[QualityRadar {alert.level.upper()}] {alert.metric} breach"
        msg["From"] = cfg["from_addr"]
        msg["To"] = ", ".join(cfg["to_addrs"])
        with smtplib.SMTP_SSL(cfg["smtp_host"], cfg.get("smtp_port", 465)) as server:
            server.login(cfg["from_addr"], cfg["password"])
            server.sendmail(cfg["from_addr"], cfg["to_addrs"], msg.as_string())
        logger.info("Email alert sent")

    @property
    def alert_history(self) -> list[Alert]:
        return list(self._alert_history)

    def clear_history(self) -> None:
        self._alert_history.clear()
