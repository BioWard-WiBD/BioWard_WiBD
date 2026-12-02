"""API tests for BioWard FastAPI backend."""

from pathlib import Path
from typing import Dict

import pytest
from fastapi.testclient import TestClient

from src.app import create_app


ADMIN_HEADERS = {"X-API-Key": "test-admin-token"}
REVIEWER_HEADERS = {"X-API-Key": "test-reviewer-token"}
ANALYST_HEADERS = {"X-API-Key": "test-analyst-token"}

SYNTHETIC_FRAUD_CASE: Dict[str, object] = {
    "case_id": "CASE-TEST-9001",
    "patient_id": "PAT-1001",
    "phone_number": "+1-555-0101",
    "medication": "Ozempic 1mg",
    "pharmacy_location": "San Jose, CA",
    "pharmacist_note": "Suspected unauthorized pickup attempt.",
    "extra": {
        "rx_id": "RX-9001",
        "incident_timestamp": "2026-12-01T14:00:00-08:00",
        "pharmacist_id": "PHARM-01",
        "pharmacist_testimony": "Individual attempted pickup without valid ID and fled.",
    },
}


@pytest.fixture(autouse=True)
def _force_mock_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BIOWARD_MOCK_LLM", "true")


@pytest.fixture()
def db_file(tmp_path: Path) -> str:
    return str(tmp_path / "test_bioward.db")


@pytest.fixture()
def client(db_file: str) -> TestClient:
    app = create_app(db_path=db_file)
    return TestClient(app)


def test_authentication_required_and_invalid_rejected(client: TestClient) -> None:
    resp_missing = client.get("/audit-logs")
    assert resp_missing.status_code == 401

    resp_invalid = client.get("/audit-logs", headers={"X-API-Key": "wrong-token"})
    assert resp_invalid.status_code == 401


def test_role_based_permissions(client: TestClient) -> None:
    create_resp = client.post("/cases", json=SYNTHETIC_FRAUD_CASE, headers=ANALYST_HEADERS)
    assert create_resp.status_code == 201

    # Analyst cannot approve/reject
    approve_resp = client.post(
        f"/cases/{SYNTHETIC_FRAUD_CASE['case_id']}/decision",
        json={"decision": "approve", "note": "Analyst trying to approve"},
        headers=ANALYST_HEADERS,
    )
    assert approve_resp.status_code == 403

    # Reviewer cannot toggle Agent Halt
    halt_resp = client.post(
        "/admin/halt",
        json={"halted": True, "reason": "Reviewer trying to halt"},
        headers=REVIEWER_HEADERS,
    )
    assert halt_resp.status_code == 403


def test_explicit_human_approval_and_rejection(client: TestClient) -> None:
    # 1. Case creation must NOT auto-approve
    create_resp = client.post("/cases", json=SYNTHETIC_FRAUD_CASE, headers=ANALYST_HEADERS)
    assert create_resp.status_code == 201
    data = create_resp.json()
    assert data["status"] == "PENDING_HUMAN_APPROVAL"
    assert data["redacted_payload"] is not None

    # 2. Reviewer approves -> submits redacted insurance report
    approve_resp = client.post(
        f"/cases/{SYNTHETIC_FRAUD_CASE['case_id']}/decision",
        json={"decision": "approve", "note": "Verified CMIA redaction."},
        headers=REVIEWER_HEADERS,
    )
    assert approve_resp.status_code == 200
    assert approve_resp.json()["status"] == "SUBMITTED_INSURANCE_REPORT"

    # 3. Separate case rejected by reviewer
    reject_case = dict(SYNTHETIC_FRAUD_CASE, case_id="CASE-TEST-9002")
    client.post("/cases", json=reject_case, headers=ANALYST_HEADERS)
    reject_resp = client.post(
        "/cases/CASE-TEST-9002/decision",
        json={"decision": "reject", "note": "Insufficient evidence."},
        headers=REVIEWER_HEADERS,
    )
    assert reject_resp.status_code == 200
    assert reject_resp.json()["status"] == "REJECTED_BY_HUMAN"


def test_sqlite_persistence_across_app_restarts(db_file: str) -> None:
    client1 = TestClient(create_app(db_path=db_file))
    client1.post("/cases", json=SYNTHETIC_FRAUD_CASE, headers=ANALYST_HEADERS)
    client1.post(
        "/admin/halt",
        json={"halted": True, "reason": "Persisted maintenance halt"},
        headers=ADMIN_HEADERS,
    )

    # New app instance pointing to the same SQLite file
    client2 = TestClient(create_app(db_path=db_file))
    case_resp = client2.get(f"/cases/{SYNTHETIC_FRAUD_CASE['case_id']}", headers=ANALYST_HEADERS)
    assert case_resp.status_code == 200
    assert case_resp.json()["status"] == "PENDING_HUMAN_APPROVAL"

    halt_resp = client2.get("/admin/halt", headers=ANALYST_HEADERS)
    assert halt_resp.status_code == 200
    assert halt_resp.json()["halted"] is True

    logs_resp = client2.get("/audit-logs", headers=ANALYST_HEADERS)
    assert logs_resp.status_code == 200
    assert logs_resp.json()["count"] >= 2


def test_admin_agent_halt_blocks_investigations_and_submissions(client: TestClient) -> None:
    # Create a pending case first
    client.post("/cases", json=SYNTHETIC_FRAUD_CASE, headers=ANALYST_HEADERS)

    # Admin activates Halt
    halt_on = client.post(
        "/admin/halt",
        json={"halted": True, "reason": "Emergency stop"},
        headers=ADMIN_HEADERS,
    )
    assert halt_on.status_code == 200
    assert halt_on.json()["halted"] is True

    # Approval/submission is blocked while halted
    blocked_decision = client.post(
        f"/cases/{SYNTHETIC_FRAUD_CASE['case_id']}/decision",
        json={"decision": "approve", "note": "Should be blocked"},
        headers=REVIEWER_HEADERS,
    )
    assert blocked_decision.status_code == 409

    # New case investigation halts immediately
    halted_case = dict(SYNTHETIC_FRAUD_CASE, case_id="CASE-TEST-9003")
    halted_resp = client.post("/cases", json=halted_case, headers=ANALYST_HEADERS)
    assert halted_resp.status_code == 201
    assert halted_resp.json()["status"] == "HALT_ADMIN_STOP"

    # Admin deactivates Halt
    halt_off = client.post(
        "/admin/halt",
        json={"halted": False, "reason": "Resumed"},
        headers=ADMIN_HEADERS,
    )
    assert halt_off.status_code == 200
    assert halt_off.json()["halted"] is False
