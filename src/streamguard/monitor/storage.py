"""Lightweight SQLite (WAL mode) persistence for incidents, RCA reports, and audit logs."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from streamguard.common.schemas import AuditLogEntry, RootCauseReport


class IncidentStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS incidents (
                incident_id TEXT PRIMARY KEY,
                incident_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                status TEXT NOT NULL,
                detected_at REAL NOT NULL,
                resolved_at REAL,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_incidents_detected ON incidents(detected_at DESC);

            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                action TEXT NOT NULL,
                incident_id TEXT,
                outcome TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(timestamp DESC);
            """
        )
        self._conn.commit()

    def upsert_incident(self, report: RootCauseReport) -> None:
        self._conn.execute(
            """
            INSERT INTO incidents (incident_id, incident_type, severity, status, detected_at, resolved_at, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(incident_id) DO UPDATE SET
                status = excluded.status,
                resolved_at = excluded.resolved_at,
                payload_json = excluded.payload_json
            """,
            (
                report.incident_id,
                report.incident_type.value,
                report.severity.value,
                report.status.value,
                report.detected_at,
                report.resolved_at,
                report.model_dump_json(),
            ),
        )
        self._conn.commit()

    def add_audit(self, entry: AuditLogEntry) -> None:
        self._conn.execute(
            """
            INSERT INTO audit_log (timestamp, action, incident_id, outcome, payload_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                entry.timestamp,
                entry.action,
                entry.incident_id,
                entry.outcome,
                entry.model_dump_json(),
            ),
        )
        self._conn.commit()

    def list_incidents(self, limit: int = 50) -> list[dict[str, Any]]:
        cur = self._conn.execute(
            "SELECT payload_json FROM incidents ORDER BY detected_at DESC LIMIT ?", (limit,)
        )
        return [json.loads(row[0]) for row in cur.fetchall()]

    def get_incident(self, incident_id: str) -> dict[str, Any] | None:
        cur = self._conn.execute(
            "SELECT payload_json FROM incidents WHERE incident_id = ?", (incident_id,)
        )
        row = cur.fetchone()
        return json.loads(row[0]) if row else None

    def list_audit(self, limit: int = 100) -> list[dict[str, Any]]:
        cur = self._conn.execute(
            "SELECT payload_json FROM audit_log ORDER BY timestamp DESC LIMIT ?", (limit,)
        )
        return [json.loads(row[0]) for row in cur.fetchall()]

    def clear_all(self) -> None:
        self._conn.execute("DELETE FROM incidents")
        self._conn.execute("DELETE FROM audit_log")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
