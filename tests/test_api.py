"""API tests for BioWard FastAPI backend."""

import base64
import hashlib
import hmac
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import pytest
from fastapi.testclient import TestClient

TEST_ASSERTION_SECRET = "test-assertion-secret"
os.environ.setdefault("BIOWARD_ASSERTION_SECRET", TEST_ASSERTION_SECRET)

from src.app import create_app


def make_assertion(
    user_id: str,
    role: str,
    *,
    pharmacy_id: Optional[str] = None,
    secret: str = TEST_ASSERTION_SECRET,
    aud: str = "bioward-api",
    iat: Optional[float] = None,
    exp: Optional[float] = None,
) -> str:
    now = time.time()
    payload: Dict[str, Any] = {
        "sub": user_id,
        "role": role,
        "aud": aud,
        "iat": iat if iat is not None else now,
        "exp": exp if exp is not None else now + 120,
    }
    if pharmacy_id is not None:
        payload["pharmacy_id"] = pharmacy_id
    payload_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).decode("ascii").rstrip("=")
    sig = hmac.new(secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"{payload_b64}.{sig_b64}"


def auth_headers(
    user_id: str,
    role: str,
    *,
    pharmacy_id: Optional[str] = None,
    **kwargs: Any,
) -> Dict[str, str]:
    return {"X-BioWard-Assertion": make_assertion(user_id, role, pharmacy_id=pharmacy_id, **kwargs)}


ADMIN_HEADERS = auth_headers("b44-admin-1", "ADMINISTRATOR")
PHARMACIST_HEADERS = auth_headers("b44-pharm-1", "PHARMACIST", pharmacy_id="PHARM-SITE-01")
OTHER_PHARMACIST_HEADERS = auth_headers("b44-pharm-2", "PHARMACIST", pharmacy_id="PHARM-SITE-02")
UNASSIGNED_PHARMACIST_HEADERS = auth_headers("b44-pharm-3", "PHARMACIST")
PATIENT_HEADERS = auth_headers("b44-patient-1", "PATIENT")
OTHER_PATIENT_HEADERS = auth_headers("b44-patient-2", "PATIENT")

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
    monkeypatch.setenv("BIOWARD_ASSERTION_SECRET", TEST_ASSERTION_SECRET)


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


def test_duplicate_case_id_rejected_and_preserves_existing_record(client: TestClient) -> None:
    create_resp = client.post("/cases", json=SYNTHETIC_FRAUD_CASE, headers=PHARMACIST_HEADERS)
    assert create_resp.status_code == 201
    case_id = SYNTHETIC_FRAUD_CASE["case_id"]

    # Same pharmacy duplicate submission is rejected with 409
    dup_resp = client.post("/cases", json=SYNTHETIC_FRAUD_CASE, headers=PHARMACIST_HEADERS)
    assert dup_resp.status_code == 409

    # Cross-pharmacy overwrite attempt is rejected with 409 and does not overwrite ownership
    cross_payload = dict(SYNTHETIC_FRAUD_CASE, medication="Tampered Med")
    cross_resp = client.post("/cases", json=cross_payload, headers=OTHER_PHARMACIST_HEADERS)
    assert cross_resp.status_code == 409

    admin_case = client.get(f"/cases/{case_id}", headers=ADMIN_HEADERS).json()
    assert admin_case["pharmacy_id"] == "PHARM-SITE-01"
    assert admin_case["report"]["medication"] == "Ozempic 1mg"


def test_role_specific_response_filtering(client: TestClient) -> None:
    # Pharmacist POST /cases response is filtered
    create_resp = client.post("/cases", json=SYNTHETIC_FRAUD_CASE, headers=PHARMACIST_HEADERS)
    assert create_resp.status_code == 201
    pharm_post = create_resp.json()
    assert pharm_post["case_id"] == SYNTHETIC_FRAUD_CASE["case_id"]
    assert pharm_post["pharmacy_id"] == "PHARM-SITE-01"
    assert "pickup_info" in pharm_post
    for forbidden in ("reasoning_trace", "self_audit", "redacted_payload", "approvals", "report"):
        assert forbidden not in pharm_post

    # Pharmacist GET /cases/{case_id} response is filtered
    pharm_get = client.get(
        f"/cases/{SYNTHETIC_FRAUD_CASE['case_id']}", headers=PHARMACIST_HEADERS
    ).json()
    for forbidden in ("reasoning_trace", "self_audit", "redacted_payload", "approvals", "report"):
        assert forbidden not in pharm_get

    # Patient GET and POST /patient-response are filtered
    client.post(
        "/admin/patient-mappings",
        json={"base44_user_id": "b44-patient-1", "patient_id": "PAT-1001"},
        headers=ADMIN_HEADERS,
    )
    pat_get = client.get(
        f"/cases/{SYNTHETIC_FRAUD_CASE['case_id']}", headers=PATIENT_HEADERS
    ).json()
    assert "next_steps" in pat_get
    assert "patient_responses" in pat_get
    for forbidden in (
        "reasoning_trace",
        "self_audit",
        "redacted_payload",
        "approvals",
        "report",
        "escalation_reason",
        "pharmacy_id",
    ):
        assert forbidden not in pat_get

    pat_resp = client.post(
        f"/cases/{SYNTHETIC_FRAUD_CASE['case_id']}/patient-response",
        json={"response": "confirm", "note": "Confirmed"},
        headers=PATIENT_HEADERS,
    ).json()
    for forbidden in (
        "reasoning_trace",
        "self_audit",
        "redacted_payload",
        "approvals",
        "report",
        "escalation_reason",
        "pharmacy_id",
    ):
        assert forbidden not in pat_resp

    # Administrator receives complete investigation record
    admin_get = client.get(
        f"/cases/{SYNTHETIC_FRAUD_CASE['case_id']}", headers=ADMIN_HEADERS
    ).json()
    assert "reasoning_trace" in admin_get
    assert "self_audit" in admin_get
    assert "redacted_payload" in admin_get
    assert "report" in admin_get


def test_role_based_permissions(client: TestClient) -> None:
    create_resp = client.post("/cases", json=SYNTHETIC_FRAUD_CASE, headers=PHARMACIST_HEADERS)
    assert create_resp.status_code == 201
    case_id = SYNTHETIC_FRAUD_CASE["case_id"]

    # Pharmacist can view case
    assert client.get(f"/cases/{case_id}", headers=PHARMACIST_HEADERS).status_code == 200

    # Pharmacist cannot approve/reject, view audit logs, or view/toggle Agent Halt
    assert client.post(
        f"/cases/{case_id}/decision",
        json={"decision": "approve", "note": "Pharmacist trying to approve"},
        headers=PHARMACIST_HEADERS,
    ).status_code == 403
    assert client.get("/audit-logs", headers=PHARMACIST_HEADERS).status_code == 403
    assert client.get("/admin/halt", headers=PHARMACIST_HEADERS).status_code == 403
    assert client.post(
        "/admin/halt",
        json={"halted": True, "reason": "Pharmacist trying to halt"},
        headers=PHARMACIST_HEADERS,
    ).status_code == 403
    assert client.post(
        f"/cases/{case_id}/patient-response",
        json={"response": "confirm", "note": "Pharmacist spoofing patient"},
        headers=PHARMACIST_HEADERS,
    ).status_code == 403

    # Patient cannot create cases, decide, view audit logs, or view/toggle Agent Halt
    assert client.post("/cases", json=SYNTHETIC_FRAUD_CASE, headers=PATIENT_HEADERS).status_code == 403
    assert client.post(
        f"/cases/{case_id}/decision",
        json={"decision": "approve", "note": "Patient trying to approve"},
        headers=PATIENT_HEADERS,
    ).status_code == 403
    assert client.get("/audit-logs", headers=PATIENT_HEADERS).status_code == 403
    assert client.get("/admin/halt", headers=PATIENT_HEADERS).status_code == 403
    assert client.post(
        "/admin/halt",
        json={"halted": True, "reason": "Patient trying to halt"},
        headers=PATIENT_HEADERS,
    ).status_code == 403


def test_patient_ownership_and_response(client: TestClient) -> None:
    create_resp = client.post("/cases", json=SYNTHETIC_FRAUD_CASE, headers=PHARMACIST_HEADERS)
    assert create_resp.status_code == 201
    case_id = SYNTHETIC_FRAUD_CASE["case_id"]

    # Without an explicit Base44-user-to-patient_id mapping, patient access is denied
    assert client.get(f"/cases/{case_id}", headers=PATIENT_HEADERS).status_code == 403
    assert client.post(
        f"/cases/{case_id}/patient-response",
        json={"response": "confirm", "note": "Unmapped"},
        headers=PATIENT_HEADERS,
    ).status_code == 403

    # Patients and pharmacists cannot create or modify patient mappings
    assert client.post(
        "/admin/patient-mappings",
        json={"base44_user_id": "b44-patient-1", "patient_id": "PAT-1001"},
        headers=PATIENT_HEADERS,
    ).status_code == 403
    assert client.post(
        "/admin/patient-mappings",
        json={"base44_user_id": "b44-patient-1", "patient_id": "PAT-1001"},
        headers=PHARMACIST_HEADERS,
    ).status_code == 403

    # Administrator registers explicit mapping between Base44 user ID and synthetic patient_id
    map_resp = client.post(
        "/admin/patient-mappings",
        json={"base44_user_id": "b44-patient-1", "patient_id": "PAT-1001"},
        headers=ADMIN_HEADERS,
    )
    assert map_resp.status_code == 200

    # Mapped owner patient can view their own case
    own_resp = client.get(f"/cases/{case_id}", headers=PATIENT_HEADERS)
    assert own_resp.status_code == 200

    # Other patient cannot view or respond to another patient's case
    assert client.get(f"/cases/{case_id}", headers=OTHER_PATIENT_HEADERS).status_code == 403
    assert client.post(
        f"/cases/{case_id}/patient-response",
        json={"response": "dispute", "note": "Not my case"},
        headers=OTHER_PATIENT_HEADERS,
    ).status_code == 403

    # Mapped owner patient can confirm or dispute their own transaction
    dispute_resp = client.post(
        f"/cases/{case_id}/patient-response",
        json={"response": "dispute", "note": "I did not authorize this pickup."},
        headers=PATIENT_HEADERS,
    )
    assert dispute_resp.status_code == 200
    data = dispute_resp.json()
    assert len(data["patient_responses"]) == 1
    assert data["patient_responses"][0]["response"] == "dispute"
    assert data["patient_responses"][0]["patient_id"] == "b44-patient-1"

    # Audit log records the authenticated Base44 patient actor
    logs = client.get(f"/audit-logs?case_id={case_id}", headers=ADMIN_HEADERS).json()["logs"]
    assert any(log["actor"] == "b44-patient-1" and log["action"] == "patient_dispute" for log in logs)


def test_pharmacist_pharmacy_ownership(client: TestClient) -> None:
    # Pharmacist without a pharmacy_id in their signed assertion cannot create cases
    assert client.post(
        "/cases", json=SYNTHETIC_FRAUD_CASE, headers=UNASSIGNED_PHARMACIST_HEADERS
    ).status_code == 403

    # Pharmacist at PHARM-SITE-01 creates a case
    create_resp = client.post("/cases", json=SYNTHETIC_FRAUD_CASE, headers=PHARMACIST_HEADERS)
    assert create_resp.status_code == 201
    case_id = SYNTHETIC_FRAUD_CASE["case_id"]

    # Same pharmacy can retrieve it; different pharmacy or unassigned pharmacist is denied
    assert client.get(f"/cases/{case_id}", headers=PHARMACIST_HEADERS).status_code == 200
    assert client.get(f"/cases/{case_id}", headers=OTHER_PHARMACIST_HEADERS).status_code == 403
    assert client.get(f"/cases/{case_id}", headers=UNASSIGNED_PHARMACIST_HEADERS).status_code == 403

    # Administrator retains access across pharmacies
    assert client.get(f"/cases/{case_id}", headers=ADMIN_HEADERS).status_code == 200


def test_signed_assertion_security_checks(client: TestClient) -> None:
    # Browser-supplied identity headers without a signed assertion are rejected
    assert client.get(
        "/audit-logs",
        headers={"X-User-Id": "b44-admin-1", "X-User-Role": "ADMINISTRATOR"},
    ).status_code == 401

    # Expired assertion is rejected
    expired = make_assertion(
        "b44-admin-1", "ADMINISTRATOR", iat=time.time() - 300, exp=time.time() - 10
    )
    assert client.get("/audit-logs", headers={"X-BioWard-Assertion": expired}).status_code == 401

    # Invalid signature is rejected
    bad_sig = make_assertion("b44-admin-1", "ADMINISTRATOR", secret="wrong-secret")
    assert client.get("/audit-logs", headers={"X-BioWard-Assertion": bad_sig}).status_code == 401

    # Incorrect audience is rejected
    bad_aud = make_assertion("b44-admin-1", "ADMINISTRATOR", aud="other-service")
    assert client.get("/audit-logs", headers={"X-BioWard-Assertion": bad_aud}).status_code == 401

    # Role tampering (modifying payload without re-signing) is rejected
    valid = make_assertion("b44-patient-1", "PATIENT")
    payload_b64, sig_b64 = valid.split(".")
    tampered_payload = base64.urlsafe_b64encode(
        json.dumps(
            {
                "sub": "b44-patient-1",
                "role": "ADMINISTRATOR",
                "aud": "bioward-api",
                "iat": time.time(),
                "exp": time.time() + 120,
            }
        ).encode("utf-8")
    ).decode("ascii").rstrip("=")
    assert client.get(
        "/audit-logs", headers={"X-BioWard-Assertion": f"{tampered_payload}.{sig_b64}"}
    ).status_code == 401

    # Unknown/legacy role inside a validly signed assertion is rejected with 403
    unknown_role = make_assertion("b44-rev-1", "REVIEWER")
    assert client.get("/audit-logs", headers={"X-BioWard-Assertion": unknown_role}).status_code == 403


def test_explicit_human_approval_and_rejection(client: TestClient) -> None:
    # 1. Case creation must NOT auto-approve
    create_resp = client.post("/cases", json=SYNTHETIC_FRAUD_CASE, headers=PHARMACIST_HEADERS)
    assert create_resp.status_code == 201
    data = create_resp.json()
    assert data["status"] == "PENDING_HUMAN_APPROVAL"
    assert "redacted_payload" not in data
    admin_data = client.get(f"/cases/{data['case_id']}", headers=ADMIN_HEADERS).json()
    assert admin_data["redacted_payload"] is not None

    # 2. Reviewer approves -> submits redacted insurance report
    approve_resp = client.post(
        f"/cases/{SYNTHETIC_FRAUD_CASE['case_id']}/decision",
        json={"decision": "approve", "note": "Verified CMIA redaction."},
        headers=ADMIN_HEADERS,
    )
    assert approve_resp.status_code == 200
    assert approve_resp.json()["status"] == "SUBMITTED_INSURANCE_REPORT"

    # 3. Separate case rejected by reviewer
    reject_case = dict(SYNTHETIC_FRAUD_CASE, case_id="CASE-TEST-9002")
    client.post("/cases", json=reject_case, headers=PHARMACIST_HEADERS)
    reject_resp = client.post(
        "/cases/CASE-TEST-9002/decision",
        json={"decision": "reject", "note": "Insufficient evidence."},
        headers=ADMIN_HEADERS,
    )
    assert reject_resp.status_code == 200
    assert reject_resp.json()["status"] == "REJECTED_BY_HUMAN"


def test_sqlite_persistence_across_app_restarts(db_file: str) -> None:
    client1 = TestClient(create_app(db_path=db_file))
    client1.post("/cases", json=SYNTHETIC_FRAUD_CASE, headers=PHARMACIST_HEADERS)
    client1.post(
        "/admin/halt",
        json={"halted": True, "reason": "Persisted maintenance halt"},
        headers=ADMIN_HEADERS,
    )

    # New app instance pointing to the same SQLite file
    client2 = TestClient(create_app(db_path=db_file))
    case_resp = client2.get(f"/cases/{SYNTHETIC_FRAUD_CASE['case_id']}", headers=PHARMACIST_HEADERS)
    assert case_resp.status_code == 200
    assert case_resp.json()["status"] == "PENDING_HUMAN_APPROVAL"

    halt_resp = client2.get("/admin/halt", headers=ADMIN_HEADERS)
    assert halt_resp.status_code == 200
    assert halt_resp.json()["halted"] is True

    logs_resp = client2.get("/audit-logs", headers=ADMIN_HEADERS)
    assert logs_resp.status_code == 200
    assert logs_resp.json()["count"] >= 2


def test_admin_agent_halt_blocks_investigations_and_submissions(client: TestClient) -> None:
    # Create a pending case first
    client.post("/cases", json=SYNTHETIC_FRAUD_CASE, headers=PHARMACIST_HEADERS)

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
        headers=ADMIN_HEADERS,
    )
    assert blocked_decision.status_code == 409

    # New case investigation halts immediately
    halted_case = dict(SYNTHETIC_FRAUD_CASE, case_id="CASE-TEST-9003")
    halted_resp = client.post("/cases", json=halted_case, headers=PHARMACIST_HEADERS)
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


@pytest.mark.parametrize(
    "env_var",
    ["BIOWARD_ASSERTION_SECRET"],
)
@pytest.mark.parametrize("mode", ["missing", "empty", "whitespace"])
def test_startup_fails_on_missing_or_empty_auth_tokens(
    monkeypatch: pytest.MonkeyPatch, db_file: str, env_var: str, mode: str
) -> None:
    if mode == "missing":
        monkeypatch.delenv(env_var, raising=False)
    elif mode == "empty":
        monkeypatch.setenv(env_var, "")
    else:
        monkeypatch.setenv(env_var, "   ")

    with pytest.raises(RuntimeError) as exc_info:
        create_app(db_path=db_file)

    message = str(exc_info.value)
    assert env_var in message
    assert TEST_ASSERTION_SECRET not in message


def test_valid_authentication_with_all_configured_tokens(client: TestClient) -> None:
    # Analyst can create a case
    analyst_resp = client.post(
        "/cases",
        json=dict(SYNTHETIC_FRAUD_CASE, case_id="CASE-AUTH-ANALYST"),
        headers=PHARMACIST_HEADERS,
    )
    assert analyst_resp.status_code == 201

    # Reviewer can read audit logs
    reviewer_resp = client.get("/audit-logs", headers=ADMIN_HEADERS)
    assert reviewer_resp.status_code == 200

    # Admin can toggle halt
    admin_resp = client.post(
        "/admin/halt",
        json={"halted": False, "reason": "Auth check"},
        headers=ADMIN_HEADERS,
    )
    assert admin_resp.status_code == 200


def test_health_does_not_expose_halt_state(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body == {"status": "ok"}
    assert "agent_halted" not in body


def test_bearer_token_authentication_works(client: TestClient) -> None:
    pharmacist_resp = client.post(
        "/cases",
        json=dict(SYNTHETIC_FRAUD_CASE, case_id="CASE-BEARER-001"),
        headers={
            "Authorization": f"Bearer {make_assertion('b44-pharm-1', 'PHARMACIST', pharmacy_id='PHARM-SITE-01')}"
        },
    )
    assert pharmacist_resp.status_code == 201

    admin_logs_resp = client.get(
        "/audit-logs",
        headers={"Authorization": f"Bearer {make_assertion('b44-admin-1', 'ADMINISTRATOR')}"},
    )
    assert admin_logs_resp.status_code == 200

    admin_resp = client.post(
        "/admin/halt",
        json={"halted": False, "reason": "Bearer auth check"},
        headers={"Authorization": f"Bearer {make_assertion('b44-admin-1', 'ADMINISTRATOR')}"},
    )
    assert admin_resp.status_code == 200


@pytest.mark.parametrize(
    ("method", "path", "kwargs"),
    [
        ("POST", "/cases", {"json": SYNTHETIC_FRAUD_CASE}),
        ("GET", f"/cases/{SYNTHETIC_FRAUD_CASE['case_id']}", {}),
        (
            "POST",
            f"/cases/{SYNTHETIC_FRAUD_CASE['case_id']}/patient-response",
            {"json": {"response": "confirm", "note": "Unauthenticated"}},
        ),
        (
            "POST",
            f"/cases/{SYNTHETIC_FRAUD_CASE['case_id']}/decision",
            {"json": {"decision": "approve", "note": "Unauthenticated"}},
        ),
        ("GET", "/audit-logs", {}),
        ("GET", "/admin/halt", {}),
        ("POST", "/admin/halt", {"json": {"halted": True, "reason": "Unauthenticated"}}),
    ],
)
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"X-API-Key": "wrong-token"},
        {"Authorization": "Bearer wrong-token"},
    ],
)
def test_all_protected_endpoints_reject_missing_and_invalid_credentials(
    client: TestClient,
    method: str,
    path: str,
    kwargs: Dict[str, object],
    headers: Dict[str, str],
) -> None:
    resp = client.request(method, path, headers=headers, **kwargs)
    assert resp.status_code == 401


@pytest.mark.parametrize("initial_decision", ["approve", "reject"])
@pytest.mark.parametrize("second_decision", ["approve", "reject"])
def test_decided_case_cannot_receive_another_decision(
    client: TestClient,
    initial_decision: str,
    second_decision: str,
) -> None:
    case_id = f"CASE-DECIDED-{initial_decision}-{second_decision}"
    create_resp = client.post(
        "/cases",
        json=dict(SYNTHETIC_FRAUD_CASE, case_id=case_id),
        headers=PHARMACIST_HEADERS,
    )
    assert create_resp.status_code == 201

    first_resp = client.post(
        f"/cases/{case_id}/decision",
        json={"decision": initial_decision, "note": "Initial decision"},
        headers=ADMIN_HEADERS,
    )
    assert first_resp.status_code == 200

    second_resp = client.post(
        f"/cases/{case_id}/decision",
        json={"decision": second_decision, "note": "Duplicate decision"},
        headers=ADMIN_HEADERS,
    )
    assert second_resp.status_code == 409
