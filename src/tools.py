"""Mock external integrations, synthetic datasets, and safety guards for BioWard.

All patient records, pharmacy transactions, MFA responses, and insurance
submissions in this module are strictly synthetic for prototype evaluation.
No real PHI/PII or production credentials are used.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Union


class AgentHaltError(RuntimeError):
    """Raised when the Administrator Agent Halt toggle is engaged."""


class CMIARedactionViolationError(ValueError):
    """Raised if an outbound insurance payload contains unredacted PHI."""


class RuntimeControlState:
    """Thread-safe-style runtime control state for Agent Halt and tool call caps."""

    def __init__(self) -> None:
        self._halted: bool = os.getenv("BIOWARD_AGENT_HALT", "false").lower() == "true"
        self.halt_reason: Optional[str] = None
        self.tool_calls_used: int = 0
        self.max_tool_calls: int = int(os.getenv("BIOWARD_MAX_TOOL_CALLS", "20"))

    @property
    def is_halted(self) -> bool:
        env_halt = os.getenv("BIOWARD_AGENT_HALT", "false").lower() == "true"
        return self._halted or env_halt

    def trigger_halt(self, reason: str = "Administrator emergency halt engaged") -> None:
        self._halted = True
        self.halt_reason = reason
        print(f"\n[BIOWARD][STOP-RULE] AGENT HALT TRIGGERED: {reason}")

    def reset_run_counters(self) -> None:
        self.tool_calls_used = 0

    def check_before_tool_call(self, tool_name: str) -> None:
        if self.is_halted:
            reason = self.halt_reason or "BIOWARD_AGENT_HALT is enabled"
            raise AgentHaltError(
                f"Blocked tool execution '{tool_name}': {reason}. "
                "Route unresolved case state to human review."
            )
        if self.tool_calls_used >= self.max_tool_calls:
            raise RuntimeError(
                f"Tool call limit reached ({self.max_tool_calls}). "
                "Halting run and escalating case to manual review."
            )
        self.tool_calls_used += 1


# Global runtime controller inspected before every tool execution.
RUNTIME_CONTROL = RuntimeControlState()


@dataclass
class DecisionLogEntry:
    """Audit schema defined in BioWard Responsible AI Build Rules (Part 3)."""

    timestamp: str
    item_id: str
    case_id: str
    ai_proposal: str
    ai_confidence: str
    human_action: str  # "approve", "reject", "edit", or "pending"
    human_note: str
    seconds_spent: float
    reviewer_role: str = "fraud_investigator"
    tool_name: str = ""
    tool_outcome: str = ""
    evidence_reference: str = ""
    approval_id: str = ""


class DecisionAuditLogger:
    """Append-only redacted audit logger for AI proposals and human overrides."""

    def __init__(self) -> None:
        self._entries: List[DecisionLogEntry] = []

    def log(
        self,
        *,
        case_id: str,
        item_id: str,
        ai_proposal: str,
        ai_confidence: str,
        human_action: str = "pending",
        human_note: str = "",
        seconds_spent: float = 0.0,
        reviewer_role: str = "fraud_investigator",
        tool_name: str = "",
        tool_outcome: str = "",
        evidence_reference: str = "",
        approval_id: str = "",
    ) -> DecisionLogEntry:
        entry = DecisionLogEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            item_id=item_id,
            case_id=case_id,
            ai_proposal=ai_proposal,
            ai_confidence=ai_confidence,
            human_action=human_action,
            human_note=human_note,
            seconds_spent=seconds_spent,
            reviewer_role=reviewer_role,
            tool_name=tool_name,
            tool_outcome=tool_outcome,
            evidence_reference=evidence_reference,
            approval_id=approval_id,
        )
        self._entries.append(entry)
        return entry

    def get_entries(self) -> List[Dict[str, Any]]:
        return [asdict(e) for e in self._entries]


AUDIT_LOGGER = DecisionAuditLogger()


# Synthetic patient fixtures (diverse naming conventions & realistic edge cases; zero real PHI).
SYNTHETIC_DATABRICKS_PATIENTS: Dict[str, Dict[str, Any]] = {
    "BW-1043": {
        "patient_id": "BW-1043",
        "demographics": {
            "full_name": "Jordan Rivera",
            "dob": "1990-07-14",
            "phone_number": "+1-951-555-0143",
            "primary_city": "Riverside, CA",
            "insurance_member_id": "SYN-BW-104300",
            "insurer": "Mock Pacific Health",
        },
        "prescription_timestamps": [
            {
                "rx_id": "6b0f596dc72da8af23eaf211",
                "medication": "Albuterol 90 mcg",
                "pharmacy_location": "BioWard Pharmacy · Riverside",
                "submitted_at": "2026-12-17T12:00:00-08:00",
                "status": "flagged_suspicious_pickup",
            },
        ],
        "location_alibi": {
            "verified_home_city": "San Diego, CA",
            "recent_badge_or_clinic_check_in": "San Diego Outpatient Clinic at 2026-12-17T11:40:00-08:00",
            "distance_from_flagged_pharmacy_miles": 98,
        },
        # Raw PHI that MUST be stripped under California CMIA before external insurance reporting.
        "raw_medical_history_phi": {
            "diagnoses": [
                "Mild Persistent Asthma (J45.30)",
            ],
            "clinical_notes": "Synthetic demonstration record for Base44 staging integration.",
            "unrelated_medications": ["Loratadine 10mg"],
            "lab_results": {"PeakFlow": "420 L/min"},
        },
    },
    "PAT-1001": {
        "patient_id": "PAT-1001",
        "demographics": {
            "full_name": "Elena Alvarez-Reyes",
            "dob": "1984-03-19",
            "phone_number": "+1-415-555-0142",
            "primary_city": "San Jose, CA",
            "insurance_member_id": "SYN-ABC-884210",
            "insurer": "Mock BlueCross California",
        },
        "prescription_timestamps": [
            {
                "rx_id": "RX-90411",
                "medication": "Insulin Lispro 100 units/mL",
                "pharmacy_location": "Sacramento, CA (Store #418)",
                "submitted_at": "2026-11-28T14:22:10-08:00",
                "status": "flagged_suspicious_pickup",
            },
            {
                "rx_id": "RX-89902",
                "medication": "Insulin Lispro 100 units/mL",
                "pharmacy_location": "San Jose, CA (Store #104)",
                "submitted_at": "2026-11-02T09:15:00-08:00",
                "status": "dispensed_verified",
            },
        ],
        "location_alibi": {
            "verified_home_city": "San Jose, CA",
            "recent_badge_or_clinic_check_in": "San Jose Outpatient Lab at 2026-11-28T14:05:00-08:00",
            "distance_from_flagged_pharmacy_miles": 121,
        },
        # Raw PHI that MUST be stripped under California CMIA before external insurance reporting.
        "raw_medical_history_phi": {
            "diagnoses": [
                "Type 1 Diabetes Mellitus (E10.9)",
                "Major Depressive Disorder, recurrent, moderate (F33.1)",
                "Hypothyroidism (E03.9)",
            ],
            "clinical_notes": (
                "Patient discussed work stress and family history of autoimmune disease "
                "during 2026-10-14 behavioral health consult."
            ),
            "unrelated_medications": ["Sertraline 50mg", "Levothyroxine 75mcg"],
            "lab_results": {"HbA1c": "6.8%", "TSH": "2.4 mIU/L"},
        },
    },
    "PAT-1002": {
        "patient_id": "PAT-1002",
        "demographics": {
            "full_name": "Park Ji-hoon",
            "dob": "1959-11-04",
            "phone_number": "+1-510-555-0199",
            "primary_city": "Oakland, CA",
            "insurance_member_id": "SYN-KAISER-331092",
            "insurer": "Mock Pacific Health Plan",
        },
        "prescription_timestamps": [
            {
                "rx_id": "RX-90455",
                "medication": "Apixaban 5mg",
                "pharmacy_location": "Bakersfield, CA (Store #709)",
                "submitted_at": "2026-11-28T16:40:00-08:00",
                "status": "flagged_suspicious_pickup",
            }
        ],
        "location_alibi": {
            "verified_home_city": "Oakland, CA",
            "recent_badge_or_clinic_check_in": None,
            "distance_from_flagged_pharmacy_miles": 284,
        },
        "raw_medical_history_phi": {
            "diagnoses": [
                "Atrial Fibrillation (I48.91)",
                "History of prostate biopsy — benign (Z85.46)",
            ],
            "clinical_notes": "Caregiver daughter often assists with phone calls; patient uses flip phone.",
            "unrelated_medications": ["Tamsulosin 0.4mg"],
            "lab_results": {"eGFR": "74 mL/min"},
        },
    },
    "PAT-1003": {
        "patient_id": "PAT-1003",
        "demographics": {
            "full_name": "Mohammed Al-Mansoor",
            "dob": "1976-07-28",
            "phone_number": "+1-619-555-0174",
            "primary_city": "San Diego, CA",
            "insurance_member_id": "SYN-SHIELD-557201",
            "insurer": "Mock Golden State Shield",
        },
        "prescription_timestamps": [
            {
                "rx_id": "RX-90512",
                "medication": "Albuterol HFA Inhaler",
                "pharmacy_location": "San Diego, CA (Store #211)",
                "submitted_at": "2026-11-28T11:10:00-08:00",
                "status": "flagged_suspicious_pickup",
            }
        ],
        "location_alibi": {
            "verified_home_city": "San Diego, CA",
            "recent_badge_or_clinic_check_in": "Authorized spouse pickup noted on file 2026-11-28T10:50:00-08:00",
            "distance_from_flagged_pharmacy_miles": 3,
        },
        "raw_medical_history_phi": {
            "diagnoses": ["Mild Persistent Asthma (J45.30)", "Seasonal Allergic Rhinitis (J30.2)"],
            "clinical_notes": "Patient authorized spouse Layla Al-Mansoor for temporary pickup.",
            "unrelated_medications": ["Fluticasone propionate nasal spray"],
            "lab_results": {"Spirometry_FEV1": "91% predicted"},
        },
    },
}

SYNTHETIC_MFA_RESPONSES: Dict[str, Dict[str, Any]] = {
    "+1-951-555-0143": {
        "consent_granted": True,
        "patient_confirmed_transaction": False,
        "response_status": "UNAUTHORIZED_CONFIRMED",
        "captured_html5_location": {
            "city": "San Diego, CA",
            "approx_coords": "32.7157,-117.1611",
            "accuracy_meters": 35,
            "captured_at": "2026-12-17T12:03:00-08:00",
        },
        "note": "Synthetic BW-1043 demonstration: patient denied Riverside pickup and shared San Diego HTML5 location.",
    },
    "+1-415-555-0142": {
        "consent_granted": True,
        "patient_confirmed_transaction": False,
        "response_status": "UNAUTHORIZED_CONFIRMED",
        "captured_html5_location": {
            "city": "San Jose, CA",
            "approx_coords": "37.3382,-121.8863",
            "accuracy_meters": 45,
            "captured_at": "2026-11-28T14:25:03-08:00",
        },
        "note": "Patient clicked Twilio consent link, denied Sacramento pickup, and shared San Jose HTML5 location.",
    },
    "+1-510-555-0199": {
        "consent_granted": False,
        "patient_confirmed_transaction": None,
        "response_status": "NO_RESPONSE",
        "captured_html5_location": None,
        "note": (
            "No MFA response (patient device may lack smartphone browser support). "
            "Per safety policy: DO NOT infer fraud from non-response; require alternative pharmacist verification."
        ),
    },
    "+1-619-555-0174": {
        "consent_granted": True,
        "patient_confirmed_transaction": True,
        "response_status": "AUTHORIZED_THIRD_PARTY_PICKUP",
        "captured_html5_location": {
            "city": "San Diego, CA",
            "approx_coords": "32.7157,-117.1611",
            "accuracy_meters": 60,
            "captured_at": "2026-11-28T11:12:40-08:00",
        },
        "note": "Patient confirmed authorized spouse pickup via MFA consent flow.",
    },
}


FORBIDDEN_PHI_KEYS = {
    "raw_medical_history",
    "raw_medical_history_phi",
    "diagnoses",
    "diagnosis",
    "icd10",
    "clinical_notes",
    "lab_results",
    "unrelated_medications",
    "medical_history",
    "behavioral_health",
    "ssn",
    "dob",
    "date_of_birth",
}

FORBIDDEN_PHI_TEXT_PATTERNS = [
    re.compile(r"\b[A-TV-Z][0-9]{2}\.[0-9A-TV-Z]{1,4}\b"),  # ICD-10 codes e.g. E10.9, F33.1
    re.compile(r"\b(HbA1c|TSH|eGFR|Spirometry|Depression|Psychiatric|Biopsy)\b", re.IGNORECASE),
]


def validate_cmia_redaction(payload: Dict[str, Any]) -> List[str]:
    """Verify an outbound insurance report contains no unrelated medical history / PHI.

    Returns a list of violation descriptions; empty list means CMIA check passed.
    """
    violations: List[str] = []

    def _scan(node: Any, path: str = "root") -> None:
        if isinstance(node, dict):
            for key, val in node.items():
                lower_key = str(key).strip().lower()
                if lower_key in FORBIDDEN_PHI_KEYS:
                    violations.append(f"Forbidden PHI field present at '{path}.{key}'")
                _scan(val, f"{path}.{key}")
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _scan(item, f"{path}[{idx}]")
        elif isinstance(node, str):
            for pattern in FORBIDDEN_PHI_TEXT_PATTERNS:
                match = pattern.search(node)
                if match:
                    violations.append(
                        f"Potential unredacted clinical/PHI pattern '{match.group(0)}' found at '{path}'"
                    )

    _scan(payload)
    return violations


def get_databricks_patient_context(patient_id: str) -> Dict[str, Any]:
    """Fetch synthetic patient demographics, Rx timestamps, location alibi, and raw PHI.

    Simulates a scoped read-only Databricks Lakehouse query.
    """
    RUNTIME_CONTROL.check_before_tool_call("get_databricks_patient_context")
    print(f"\n[TOOL: get_databricks_patient_context] Querying Databricks for patient_id={patient_id}...")
    time.sleep(0.6)

    record = SYNTHETIC_DATABRICKS_PATIENTS.get(patient_id)
    if not record:
        print(f"[TOOL: get_databricks_patient_context] No synthetic patient found for {patient_id}.")
        AUDIT_LOGGER.log(
            case_id=patient_id,
            item_id=f"db-{uuid.uuid4().hex[:8]}",
            ai_proposal="Retrieve scoped Databricks patient context",
            ai_confidence="n/a",
            human_action="pending",
            tool_name="get_databricks_patient_context",
            tool_outcome="NOT_FOUND",
        )
        return {
            "status": "not_found",
            "patient_id": patient_id,
            "error": f"No synthetic record found for patient_id '{patient_id}'.",
        }

    print(
        "[TOOL: get_databricks_patient_context] Retrieved synthetic demographics, "
        f"{len(record['prescription_timestamps'])} Rx events, location alibi, and raw PHI "
        "(NOTE: raw_medical_history_phi MUST be redacted under CMIA before external reporting)."
    )
    AUDIT_LOGGER.log(
        case_id=patient_id,
        item_id=f"db-{uuid.uuid4().hex[:8]}",
        ai_proposal="Retrieved scoped Databricks context for cross-referencing",
        ai_confidence="source_verified",
        human_action="pending",
        tool_name="get_databricks_patient_context",
        tool_outcome="SUCCESS",
        evidence_reference=f"databricks:synthetic:{patient_id}",
    )
    return {"status": "ok", "data": record}


def request_mfa_location_consent(phone_number: str) -> Dict[str, Any]:
    """Simulate sending a Twilio MFA consent link to capture live HTML5 location.

    Patient consent is strictly required; lack of response never implies fraud.
    """
    RUNTIME_CONTROL.check_before_tool_call("request_mfa_location_consent")
    masked_phone = f"***-***-{phone_number[-4:]}" if len(phone_number) >= 4 else "***"
    print(f"\n[TOOL: request_mfa_location_consent] Dispatching Twilio MFA consent SMS to {masked_phone}...")
    time.sleep(0.8)

    response = SYNTHETIC_MFA_RESPONSES.get(
        phone_number,
        {
            "consent_granted": False,
            "patient_confirmed_transaction": None,
            "response_status": "NO_RESPONSE",
            "captured_html5_location": None,
            "note": "No response from synthetic recipient; fall back to pharmacist physical ID check.",
        },
    )

    print(
        "[TOOL: request_mfa_location_consent] Twilio callback status="
        f"{response['response_status']} | consent_granted={response['consent_granted']}"
    )
    if response.get("captured_html5_location"):
        loc = response["captured_html5_location"]
        print(
            f"[TOOL: request_mfa_location_consent] Captured HTML5 location: "
            f"{loc['city']} (accuracy ~{loc['accuracy_meters']}m)"
        )

    AUDIT_LOGGER.log(
        case_id=masked_phone,
        item_id=f"mfa-{uuid.uuid4().hex[:8]}",
        ai_proposal="Triggered MFA consent request for transaction verification",
        ai_confidence="deterministic_event",
        human_action="pending",
        tool_name="request_mfa_location_consent",
        tool_outcome=response["response_status"],
        evidence_reference=f"twilio:synthetic:{masked_phone}",
    )
    return {"status": "ok", "phone_masked": masked_phone, "mfa_result": response}


def submit_insurance_report(json_payload: Union[Dict[str, Any], str]) -> Dict[str, Any]:
    """Submit the CMIA-redacted fraud incident report to the mock insurance REST API.

    Prints the exact outbound JSON payload to the terminal and returns a 200 response.
    Rejects any payload that violates CMIA PHI redaction rules.
    """
    RUNTIME_CONTROL.check_before_tool_call("submit_insurance_report")

    if isinstance(json_payload, str):
        try:
            parsed_payload = json.loads(json_payload)
        except json.JSONDecodeError as exc:
            return {
                "status_code": 400,
                "status": "bad_request",
                "error": f"Invalid JSON payload: {exc}",
            }
    elif isinstance(json_payload, dict):
        parsed_payload = json_payload
    else:
        return {
            "status_code": 400,
            "status": "bad_request",
            "error": "json_payload must be a JSON object or JSON string.",
        }

    violations = validate_cmia_redaction(parsed_payload)
    if violations:
        print("\n[TOOL: submit_insurance_report] BLOCKED BY CMIA GUARDRAIL!")
        for v in violations:
            print(f"  - {v}")
        raise CMIARedactionViolationError(
            "Outbound insurance payload failed CMIA redaction check: " + "; ".join(violations)
        )

    print("\n[TOOL: submit_insurance_report] Posting CMIA-redacted payload to Insurance REST API...")
    time.sleep(0.7)

    exact_json = json.dumps(parsed_payload, indent=2, sort_keys=False)
    print("================ OUTBOUND INSURANCE PAYLOAD (EXACT JSON) ================")
    print(exact_json)
    print("=========================================================================")

    submission_id = f"INS-{uuid.uuid4().hex[:10].upper()}"
    response = {
        "status_code": 200,
        "status": "success",
        "submission_id": submission_id,
        "received_at": datetime.now(timezone.utc).isoformat(),
        "message": "CMIA-redacted medical identity theft incident report accepted for quota reset review.",
    }
    print(f"[TOOL: submit_insurance_report] HTTP 200 OK | submission_id={submission_id}")

    AUDIT_LOGGER.log(
        case_id=str(parsed_payload.get("case_id", parsed_payload.get("patient_id", "unknown"))),
        item_id=submission_id,
        ai_proposal="Submitted CMIA-redacted fraud incident report to insurance API",
        ai_confidence="verified_with_evidence",
        human_action="approve" if parsed_payload.get("human_approval_id") else "pending",
        human_note=str(parsed_payload.get("human_approval_note", "")),
        tool_name="submit_insurance_report",
        tool_outcome="HTTP_200",
        evidence_reference=submission_id,
        approval_id=str(parsed_payload.get("human_approval_id", "")),
    )
    return response


TOOL_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "get_databricks_patient_context": get_databricks_patient_context,
    "request_mfa_location_consent": request_mfa_location_consent,
    "submit_insurance_report": submit_insurance_report,
}


TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "get_databricks_patient_context",
        "description": (
            "Query scoped synthetic patient demographics, prescription timestamps, "
            "location alibi, and raw medical history (PHI) from Databricks. "
            "Raw PHI returned here MUST be stripped under CMIA before external reporting."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "patient_id": {
                    "type": "string",
                    "description": "Synthetic BioWard patient identifier (e.g., 'PAT-1001').",
                }
            },
            "required": ["patient_id"],
        },
    },
    {
        "name": "request_mfa_location_consent",
        "description": (
            "Send a Twilio MFA consent link to the patient's phone number to confirm or deny "
            "the transaction and optionally capture live HTML5 location. Never infer fraud from non-response."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "phone_number": {
                    "type": "string",
                    "description": "Synthetic patient phone number on file (e.g., '+1-415-555-0142').",
                }
            },
            "required": ["phone_number"],
        },
    },
    {
        "name": "submit_insurance_report",
        "description": (
            "Submit the strictly CMIA-redacted JSON fraud incident report to the insurance provider "
            "REST API to accelerate medication quota reset. Must never include unrelated medical history, "
            "diagnoses, clinical notes, lab results, or medical-necessity judgments."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "json_payload": {
                    "type": "object",
                    "description": "Structured, CMIA-redacted JSON incident report.",
                }
            },
            "required": ["json_payload"],
        },
    },
]
