"""
modules/alert_manager.py
Module 5 — Alerting and Response Layer.
Generates, stores, deduplicates, and dispatches IDS alerts.
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, and_

from app.db.models import Alert, NetworkFlow
from app.schemas import AlertResponse
from config.settings import SEVERITY_MAP, ATTACK_LABELS

logger = logging.getLogger(__name__)

# Alert deduplication window (seconds) — suppress repeated alerts from same IP
DEDUP_WINDOW_SEC = 60


class AlertManager:
    """
    Centralised alert lifecycle manager.

    Flow:
      prediction result
        → should_alert()
        → create_alert()
        → dispatch_alert()   (SIEM / webhook / email)
        → [ACK by analyst]   acknowledge_alert()
    """

    def __init__(self):
        self._recent: Dict[str, datetime] = {}   # in-memory dedup cache

    # ── Core alert creation ───────────────────────────────────────────────────

    async def create_alert(
        self,
        db: AsyncSession,
        flow: NetworkFlow,
        prediction: Dict[str, Any],
        shap_result: Optional[Dict] = None,
    ) -> Optional[Alert]:
        """
        Persist an alert if the prediction crosses the attack threshold
        and is not a duplicate.
        """
        label = prediction["predicted_label"]
        if label == "Benign":
            return None

        if not self.should_alert(flow.src_ip, label):
            logger.debug("Alert suppressed (dedup): %s → %s", flow.src_ip, label)
            return None

        severity = SEVERITY_MAP.get(label, "medium")
        description = self._build_description(label, flow, prediction)

        alert = Alert(
            flow_id       = flow.id,
            src_ip        = flow.src_ip,
            dst_ip        = flow.dst_ip,
            src_port      = flow.src_port,
            dst_port      = flow.dst_port,
            protocol      = flow.protocol,
            attack_type   = label,
            severity      = severity,
            confidence    = prediction["confidence"],
            anomaly_score = prediction["anomaly_score"],
            description   = description,
            shap_values   = shap_result.get("shap_values") if shap_result else None,
            top_features  = shap_result.get("top_features") if shap_result else None,
        )

        db.add(alert)
        await db.flush()   # get alert.id before commit

        # Mark dedup cache
        self._recent[f"{flow.src_ip}:{label}"] = datetime.utcnow()

        # Fire and forget: dispatch notifications
        asyncio.create_task(self.dispatch_alert(alert))

        logger.info(
            "Alert created [%s] %s → %s (conf=%.2f)",
            severity.upper(), flow.src_ip, label, prediction["confidence"],
        )
        return alert

    # ── Deduplication ─────────────────────────────────────────────────────────

    def should_alert(self, src_ip: str, attack_type: str) -> bool:
        key  = f"{src_ip}:{attack_type}"
        last = self._recent.get(key)
        if last and (datetime.utcnow() - last).seconds < DEDUP_WINDOW_SEC:
            return False
        # Purge stale entries
        cutoff = datetime.utcnow() - timedelta(seconds=DEDUP_WINDOW_SEC * 2)
        self._recent = {k: v for k, v in self._recent.items() if v > cutoff}
        return True

    # ── Acknowledgement ───────────────────────────────────────────────────────

    async def acknowledge_alert(
        self,
        db: AsyncSession,
        alert_id: int,
        acknowledged_by: str,
        response_action: Optional[str] = None,
    ) -> Optional[Alert]:
        alert = await db.get(Alert, alert_id)
        if not alert:
            return None
        alert.is_acknowledged = True
        alert.acknowledged_at = datetime.utcnow()
        alert.acknowledged_by = acknowledged_by
        if response_action:
            alert.response_action = response_action
        await db.flush()
        return alert

    # ── Query helpers ─────────────────────────────────────────────────────────

    async def get_recent_alerts(
        self,
        db: AsyncSession,
        limit: int = 50,
        severity: Optional[str] = None,
        unack_only: bool = False,
    ) -> List[Alert]:
        q = select(Alert).order_by(Alert.created_at.desc()).limit(limit)
        if severity:
            q = q.where(Alert.severity == severity)
        if unack_only:
            q = q.where(Alert.is_acknowledged == False)
        result = await db.execute(q)
        return result.scalars().all()

    async def get_alert_count(
        self,
        db: AsyncSession,
        since_minutes: int = 60,
    ) -> Dict[str, int]:
        since = datetime.utcnow() - timedelta(minutes=since_minutes)
        result = await db.execute(
            select(Alert.severity, func.count(Alert.id))
            .where(Alert.created_at >= since)
            .group_by(Alert.severity)
        )
        return {row[0]: row[1] for row in result.fetchall()}

    # ── Dispatch (integrate with SIEM / webhook) ──────────────────────────────

    async def dispatch_alert(self, alert: Alert):
        """
        Send alert to external systems.
        Extend with: Splunk HEC, Elastic, PagerDuty, email, Slack.
        """
        payload = {
            "alert_id":    alert.id,
            "attack_type": alert.attack_type,
            "severity":    alert.severity,
            "src_ip":      alert.src_ip,
            "dst_ip":      alert.dst_ip,
            "confidence":  alert.confidence,
            "timestamp":   alert.created_at.isoformat(),
        }
        logger.info("Dispatching alert: %s", payload)

        # ── Example: send to Slack webhook ──
        # import httpx
        # async with httpx.AsyncClient() as client:
        #     await client.post(SLACK_WEBHOOK_URL, json={"text": str(payload)})

        # ── Example: push to Splunk HEC ──
        # async with httpx.AsyncClient() as client:
        #     await client.post(SPLUNK_HEC_URL, json={"event": payload},
        #                       headers={"Authorization": f"Splunk {SPLUNK_TOKEN}"})

        # ── Automated response: block critical IPs via firewall API ──
        if alert.severity in ("critical",) and alert.src_ip:
            await self._auto_block_ip(alert.src_ip)

    async def _auto_block_ip(self, ip: str):
        """
        Automated response — block malicious IP.
        Plug in your firewall / WAF API here.
        """
        logger.warning("AUTO-BLOCK triggered for IP: %s", ip)
        # e.g. call iptables via subprocess, or call cloud WAF API

    # ── Description builder ───────────────────────────────────────────────────

    @staticmethod
    def _build_description(label: str, flow: NetworkFlow, pred: Dict) -> str:
        return (
            f"Detected {label} attack from {flow.src_ip}:{flow.src_port} "
            f"→ {flow.dst_ip}:{flow.dst_port} ({flow.protocol}). "
            f"Model confidence: {pred['confidence']*100:.1f}%, "
            f"anomaly score: {pred['anomaly_score']:.3f}."
        )


alert_manager = AlertManager()
