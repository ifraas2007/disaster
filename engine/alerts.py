"""Deterministic Emergency Alert & Dispatch Notification Engine for RESQ-X."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from utils.validators import sanitize_csv_cell, sanitize_text


@dataclass
class AlertRecord:
    """Structured operational alert generated from live incident/simulation state."""

    alert_id: str
    severity: str  # CRITICAL, WARNING, INFO
    category: str  # CRITICAL_INCIDENT, RESOURCE_SHORTAGE, ROAD_BLOCKED, HIGH_EXPOSURE, WHAT_IF_ESCALATION, MANUAL_DISPATCH
    incident_id: str
    title: str
    message: str
    recommended_action: str
    timestamp_utc: str
    acknowledged: bool = False
    data_source_label: str = "SIMULATED_ALERT"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AlertEngine:
    """Evaluates live incidents, allocations, and What-If results into prioritized alerts."""

    SEVERITY_ORDER = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}

    def evaluate_alerts(
        self,
        incidents: List[Dict[str, Any]],
        simulation_result: Optional[Dict[str, Any]] = None,
        acknowledged_ids: Optional[Set[str]] = None,
        manual_alerts: Optional[List[AlertRecord]] = None,
    ) -> List[AlertRecord]:
        """Generate deterministic alerts from current incidents and optional simulation."""
        ack_set = acknowledged_ids or set()
        now_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        alerts: List[AlertRecord] = []

        for inc in incidents:
            inc_id = str(inc.get("incident_id", "UNKNOWN"))
            disaster = str(inc.get("disaster_type", "Disaster"))
            priority = str(inc.get("priority", "LOW"))
            risk_score = float(inc.get("risk_score", 0.0))
            people = int(inc.get("detected_people", 0))
            road_state = str(inc.get("road_accessibility", "Clear"))
            assigned_team = inc.get("assigned_rescue_team")
            src_label = (
                "SIMULATED_ALERT"
                if inc.get("data_source_label", "SIMULATED") == "SIMULATED"
                else "USER_INCIDENT_ALERT"
            )

            if priority == "CRITICAL":
                aid = f"ALT-CRIT-{inc_id}"
                alerts.append(
                    AlertRecord(
                        alert_id=aid,
                        severity="CRITICAL",
                        category="CRITICAL_INCIDENT",
                        incident_id=inc_id,
                        title=f"[CRITICAL] {inc_id} — {disaster} Risk {risk_score:.1f}/100",
                        message=(
                            f"{inc.get('title', inc_id)} reached CRITICAL priority ({risk_score:.1f}/100) "
                            f"with {people} affected/detected people."
                        ),
                        recommended_action=str(inc.get("recommended_response", "Dispatch immediate response.")),
                        timestamp_utc=now_ts,
                        acknowledged=aid in ack_set,
                        data_source_label=src_label,
                    )
                )

            if priority in ("CRITICAL", "HIGH") and not assigned_team:
                aid = f"ALT-SHORT-{inc_id}"
                alerts.append(
                    AlertRecord(
                        alert_id=aid,
                        severity="CRITICAL",
                        category="RESOURCE_SHORTAGE",
                        incident_id=inc_id,
                        title=f"[TEAM SHORTAGE] {inc_id} ({priority}) has NO assigned rescue team",
                        message=(
                            f"High-priority {disaster.lower()} incident {inc_id} currently lacks an available "
                            "rescue team assignment."
                        ),
                        recommended_action="Escalate to mutual-aid reserve units or reallocate from lower-priority sector.",
                        timestamp_utc=now_ts,
                        acknowledged=aid in ack_set,
                        data_source_label=src_label,
                    )
                )

            if road_state == "Blocked / Cut Off":
                aid = f"ALT-ROAD-{inc_id}"
                alerts.append(
                    AlertRecord(
                        alert_id=aid,
                        severity="WARNING",
                        category="ROAD_BLOCKED",
                        incident_id=inc_id,
                        title=f"[ACCESS CUT OFF] Primary road blocked at {inc_id}",
                        message=(
                            f"Road accessibility at {inc.get('title', inc_id)} is Blocked / Cut Off. "
                            "Standard ground ambulance/truck ingress may fail."
                        ),
                        recommended_action="Route via boat/airlift staging or dispatch debris-clearing engineering unit.",
                        timestamp_utc=now_ts,
                        acknowledged=aid in ack_set,
                        data_source_label=src_label,
                    )
                )

            if people >= 40:
                aid = f"ALT-CROWD-{inc_id}"
                alerts.append(
                    AlertRecord(
                        alert_id=aid,
                        severity="WARNING",
                        category="HIGH_EXPOSURE",
                        incident_id=inc_id,
                        title=f"[HIGH CROWD EXPOSURE] {people} people at {inc_id}",
                        message=f"{people} people detected/reported in active {disaster.lower()} sector {inc_id}.",
                        recommended_action="Ensure high-capacity shelter staging and medical triage capacity.",
                        timestamp_utc=now_ts,
                        acknowledged=aid in ack_set,
                        data_source_label=src_label,
                    )
                )

        if simulation_result:
            for comp in simulation_result.get("comparisons", []):
                if comp.get("assignment_status_change") == "LOST_COVERAGE":
                    inc_id = str(comp.get("incident_id", ""))
                    aid = f"ALT-SIM-LOST-{inc_id}"
                    alerts.append(
                        AlertRecord(
                            alert_id=aid,
                            severity="CRITICAL",
                            category="WHAT_IF_ESCALATION",
                            incident_id=inc_id,
                            title=f"[WHAT-IF ALERT] {inc_id} lost rescue coverage under stress test",
                            message=(
                                f"Under simulated conditions, {inc_id} lost team {comp.get('before_team')} "
                                f"(score {comp.get('before_risk_score')} -> {comp.get('after_risk_score')})."
                            ),
                            recommended_action="Pre-stage reserve team before conditions worsen.",
                            timestamp_utc=now_ts,
                            acknowledged=aid in ack_set,
                            data_source_label="SIMULATED_WHAT_IF",
                        )
                    )

        for m_alert in manual_alerts or []:
            copy_alert = AlertRecord(
                alert_id=m_alert.alert_id,
                severity=m_alert.severity,
                category=m_alert.category,
                incident_id=m_alert.incident_id,
                title=m_alert.title,
                message=m_alert.message,
                recommended_action=m_alert.recommended_action,
                timestamp_utc=m_alert.timestamp_utc,
                acknowledged=m_alert.alert_id in ack_set or m_alert.acknowledged,
                data_source_label=m_alert.data_source_label,
            )
            alerts.append(copy_alert)

        alerts.sort(key=lambda a: (a.acknowledged, self.SEVERITY_ORDER.get(a.severity, 9), a.alert_id))
        return alerts

    @staticmethod
    def build_dispatch_preview(alert: AlertRecord) -> str:
        """Create a clearly labelled simulated dispatch message template (never sent externally)."""
        return (
            f"[SIMULATED DISPATCH PREVIEW — NOT TRANSMITTED EXTERNALLY]\n"
            f"ALERT ID: {alert.alert_id} | LEVEL: {alert.severity}\n"
            f"INCIDENT: {alert.incident_id} | SOURCE: {alert.data_source_label}\n"
            f"SUMMARY: {alert.message}\n"
            f"ACTION: {alert.recommended_action}\n"
            f"TIMESTAMP (UTC): {alert.timestamp_utc}"
        )

    @staticmethod
    def create_manual_alert(
        incident_id: str,
        severity: str,
        title: str,
        message: str,
        recommended_action: str,
        counter: int = 1,
    ) -> AlertRecord:
        """Create a sanitized operator-authored simulated alert."""
        safe_sev = severity if severity in ("CRITICAL", "WARNING", "INFO") else "WARNING"
        now_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return AlertRecord(
            alert_id=f"ALT-MANUAL-{counter:03d}",
            severity=safe_sev,
            category="MANUAL_DISPATCH",
            incident_id=sanitize_text(incident_id, 64) or "GENERAL",
            title=sanitize_text(title, 140) or "Operator Field Dispatch Notice",
            message=sanitize_text(message, 400) or "Manual operational alert logged.",
            recommended_action=sanitize_text(recommended_action, 250) or "Acknowledge and coordinate response.",
            timestamp_utc=now_ts,
            acknowledged=False,
            data_source_label="SIMULATED_MANUAL_ALERT",
        )

    @staticmethod
    def export_alerts_csv(alerts: List[AlertRecord]) -> bytes:
        """Export alerts to formula-safe CSV bytes."""
        import pandas as pd

        rows = [
            {
                "alert_id": sanitize_csv_cell(a.alert_id),
                "severity": sanitize_csv_cell(a.severity),
                "category": sanitize_csv_cell(a.category),
                "incident_id": sanitize_csv_cell(a.incident_id),
                "title": sanitize_csv_cell(a.title),
                "message": sanitize_csv_cell(a.message),
                "recommended_action": sanitize_csv_cell(a.recommended_action),
                "acknowledged": a.acknowledged,
                "timestamp_utc": a.timestamp_utc,
                "data_source_label": sanitize_csv_cell(a.data_source_label),
            }
            for a in alerts
        ]
        return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
