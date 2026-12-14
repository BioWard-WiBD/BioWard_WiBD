"""Persistent SQLite storage for BioWard cases, approvals, audit logs, and Halt state."""

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BioWardStorage:
    """Thread-safe SQLite persistence layer for BioWard."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or os.getenv("BIOWARD_DB_PATH", "bioward.db")
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY,
                    report_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    steps_taken INTEGER NOT NULL,
                    reasoning_trace_json TEXT NOT NULL,
                    self_audit_json TEXT,
                    redacted_payload_json TEXT,
                    escalation_reason TEXT,
                    pharmacy_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS approvals (
                    approval_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reviewer_id TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (case_id) REFERENCES cases(case_id)
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS runtime_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_by TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS patient_responses (
                    response_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL,
                    patient_id TEXT NOT NULL,
                    response TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (case_id) REFERENCES cases(case_id)
                );

                CREATE TABLE IF NOT EXISTS patient_user_mappings (
                    base44_user_id TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(cases)").fetchall()}
            if "pharmacy_id" not in cols:
                conn.execute("ALTER TABLE cases ADD COLUMN pharmacy_id TEXT")

    def save_case(
        self,
        case_id: str,
        report: Dict[str, Any],
        status: str,
        steps_taken: int,
        reasoning_trace: List[str],
        self_audit: Optional[Dict[str, Any]],
        redacted_payload: Optional[Dict[str, Any]],
        escalation_reason: Optional[str],
        pharmacy_id: Optional[str] = None,
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cases (
                    case_id, report_json, status, steps_taken,
                    reasoning_trace_json, self_audit_json,
                    redacted_payload_json, escalation_reason,
                    pharmacy_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(case_id) DO UPDATE SET
                    report_json = excluded.report_json,
                    status = excluded.status,
                    steps_taken = excluded.steps_taken,
                    reasoning_trace_json = excluded.reasoning_trace_json,
                    self_audit_json = excluded.self_audit_json,
                    redacted_payload_json = excluded.redacted_payload_json,
                    escalation_reason = excluded.escalation_reason,
                    pharmacy_id = COALESCE(excluded.pharmacy_id, cases.pharmacy_id),
                    updated_at = excluded.updated_at
                """,
                (
                    case_id,
                    json.dumps(report),
                    status,
                    steps_taken,
                    json.dumps(reasoning_trace),
                    json.dumps(self_audit) if self_audit is not None else None,
                    json.dumps(redacted_payload) if redacted_payload is not None else None,
                    escalation_reason,
                    pharmacy_id,
                    now,
                    now,
                ),
            )

    def update_case_status(
        self,
        case_id: str,
        status: str,
        escalation_reason: Optional[str] = None,
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE cases
                SET status = ?, escalation_reason = ?, updated_at = ?
                WHERE case_id = ?
                """,
                (status, escalation_reason, now, case_id),
            )

    def get_case(self, case_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM cases WHERE case_id = ?", (case_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "case_id": row["case_id"],
            "report": json.loads(row["report_json"]),
            "status": row["status"],
            "steps_taken": row["steps_taken"],
            "reasoning_trace": json.loads(row["reasoning_trace_json"]),
            "self_audit": json.loads(row["self_audit_json"]) if row["self_audit_json"] else None,
            "redacted_payload": json.loads(row["redacted_payload_json"]) if row["redacted_payload_json"] else None,
            "escalation_reason": row["escalation_reason"],
            "pharmacy_id": row["pharmacy_id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def record_approval(
        self,
        approval_id: str,
        case_id: str,
        action: str,
        reviewer_id: str,
        note: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO approvals (approval_id, case_id, action, reviewer_id, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (approval_id, case_id, action, reviewer_id, note, _utc_now()),
            )

    def get_approvals_for_case(self, case_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM approvals WHERE case_id = ? ORDER BY created_at ASC",
                (case_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def record_patient_response(
        self,
        response_id: str,
        case_id: str,
        patient_id: str,
        response: str,
        note: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO patient_responses (response_id, case_id, patient_id, response, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (response_id, case_id, patient_id, response, note, _utc_now()),
            )

    def get_patient_responses_for_case(self, case_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM patient_responses WHERE case_id = ? ORDER BY created_at ASC",
                (case_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def set_patient_user_mapping(self, base44_user_id: str, patient_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO patient_user_mappings (base44_user_id, patient_id, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(base44_user_id) DO UPDATE SET
                    patient_id = excluded.patient_id,
                    updated_at = excluded.updated_at
                """,
                (base44_user_id, patient_id, _utc_now()),
            )

    def get_patient_id_for_user(self, base44_user_id: str) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT patient_id FROM patient_user_mappings WHERE base44_user_id = ?",
                (base44_user_id,),
            ).fetchone()
        return row["patient_id"] if row else None

    def append_audit_log(
        self,
        case_id: str,
        item_id: str,
        actor: str,
        action: str,
        details: Dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (case_id, item_id, actor, action, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (case_id, item_id, actor, action, json.dumps(details), _utc_now()),
            )

    def get_audit_logs(self, case_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if case_id:
                rows = conn.execute(
                    "SELECT * FROM audit_logs WHERE case_id = ? ORDER BY id ASC",
                    (case_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audit_logs ORDER BY id ASC"
                ).fetchall()
        return [
            {
                "id": r["id"],
                "case_id": r["case_id"],
                "item_id": r["item_id"],
                "actor": r["actor"],
                "action": r["action"],
                "details": json.loads(r["details_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def set_halt_state(self, halted: bool, reason: str, actor: str) -> None:
        now = _utc_now()
        with self._connect() as conn:
            for key, val in [("agent_halt", "true" if halted else "false"), ("halt_reason", reason)]:
                conn.execute(
                    """
                    INSERT INTO runtime_state (key, value, updated_by, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_by = excluded.updated_by,
                        updated_at = excluded.updated_at
                    """,
                    (key, val, actor, now),
                )

    def get_halt_state(self) -> Dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT key, value, updated_by, updated_at FROM runtime_state WHERE key IN ('agent_halt', 'halt_reason')"
            ).fetchall()
        data = {r["key"]: r for r in rows}
        halted = data["agent_halt"]["value"] == "true" if "agent_halt" in data else False
        reason = data["halt_reason"]["value"] if "halt_reason" in data else ""
        updated_by = data["agent_halt"]["updated_by"] if "agent_halt" in data else None
        updated_at = data["agent_halt"]["updated_at"] if "agent_halt" in data else None
        return {
            "halted": halted,
            "reason": reason,
            "updated_by": updated_by,
            "updated_at": updated_at,
        }
