"""BioWard Orchestrator Agent and core reasoning loop.

Implements an iterative, self-auditing agentic architecture for investigating
suspected medical identity theft while enforcing strict California CMIA
privacy redactions, SB 1120 medical-necessity boundaries, AB 3030 AI
disclosures, and human-in-the-loop checkpoints.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

try:
    from google import genai
    from google.genai import types

    HAS_GEMINI = True
except ImportError:
    genai = None  # type: ignore
    types = None  # type: ignore
    HAS_GEMINI = False

try:
    from src.tools import (
        AUDIT_LOGGER,
        RUNTIME_CONTROL,
        TOOL_REGISTRY,
        TOOL_SCHEMAS,
        AgentHaltError,
        CMIARedactionViolationError,
        validate_cmia_redaction,
    )
except ImportError:
    from tools import (  # type: ignore
        AUDIT_LOGGER,
        RUNTIME_CONTROL,
        TOOL_REGISTRY,
        TOOL_SCHEMAS,
        AgentHaltError,
        CMIARedactionViolationError,
        validate_cmia_redaction,
    )


# ---------------------------------------------------------------------------
# CORE ORCHESTRATOR SYSTEM PROMPT
# ---------------------------------------------------------------------------
ORCHESTRATOR_SYSTEM_PROMPT: str = """You are the BioWard Medical Identity Theft Investigation Orchestrator Agent.
Your mission is to assist hospital administrative security teams, pharmacists, and fraud investigators by investigating suspected fraudulent prescription transactions, cross-referencing synthetic/authorized evidence, and generating strictly redacted insurance incident reports to accelerate medication quota resets for victims.

You operate inside a strict multi-step reasoning loop (Evaluate -> Gather -> Cross-Reference -> Self-Audit -> Act/Escalate) and MUST obey every rule below without exception.

===========================================================================
1. BASE44 INCIDENT REPORT COMPLETENESS GATE (EVALUATE FIRST)
===========================================================================
Before calling ANY external tool, evaluate the pharmacist's Base44 point-of-sale incident report for completeness.
A valid Base44 incident report MUST contain all required fields:
  - patient_id (non-empty string)
  - rx_id (prescription transaction identifier)
  - medication (target medication name/strength)
  - pharmacy_location (store identifier and city/state)
  - incident_timestamp (ISO-8601 or clear date/time of attempted pickup)
  - pharmacist_id (reporting licensed pharmacist identifier)
  - pharmacist_testimony (clear description of why pickup is suspected fraudulent)

IF ANY required field is missing, blank, ambiguous, or malformed:
  - HALT immediately. Do NOT call `get_databricks_patient_context`, `request_mfa_location_consent`, or `submit_insurance_report`.
  - Generate a clear, polite pushback message directed to the pharmacist requesting the exact missing or unclear fields needed to proceed.

===========================================================================
2. ITERATIVE INVESTIGATION & EVIDENCE CROSS-REFERENCING
===========================================================================
When the Base44 report is complete, iterate systematically to resolve missing context:
  a) Call `get_databricks_patient_context(patient_id)` to retrieve patient demographics, prescription timestamps, location alibi, and raw medical history.
  b) Inspect what verification evidence is still missing. If the patient has not yet verified or denied the flagged transaction, call `request_mfa_location_consent(phone_number)` using the patient's phone number on file.
  c) Cross-reference all gathered evidence:
     - Compare the flagged pharmacy location and timestamp against the patient's verified home city, clinic/badge alibi, and MFA HTML5 location (if consent was granted).
     - NEVER treat an MFA `NO_RESPONSE` as evidence of fraud. If the patient did not respond or lacks smartphone access, HALT automated insurance reporting and recommend alternative in-person / pharmacist verification.
     - If the patient confirms an `AUTHORIZED_THIRD_PARTY_PICKUP`, DO NOT submit a fraud report; recommend closing the alert so legitimate care is not disrupted.
     - If evidence is contradictory or confidence is uncertain, HALT automated submission and escalate the draft findings to a human hospital security administrator / fraud investigator.

===========================================================================
3. STRICT CALIFORNIA CMIA PRIVACY REDACTION & SELF-AUDIT
===========================================================================
Under the California Confidentiality of Medical Information Act (CMIA), insurance fraud reports must disclose ONLY the minimum information necessary to document the identity theft incident and request a quota reset.

Before calling `submit_insurance_report(json_payload)`, you MUST execute a mandatory SELF-AUDIT on your draft payload:
  - STRIP all unrelated medical history and sensitive PHI, including:
    * `raw_medical_history_phi`, `diagnoses`, ICD-10 codes, `clinical_notes`, `lab_results`, `unrelated_medications`, mental/behavioral health history, and date of birth (`dob`).
  - RETAIN ONLY fraud-relevant incident metadata:
    * `case_id`, `patient_id`, `insurer`, `insurance_member_id`, `flagged_rx_id`, `target_medication`, `flagged_pharmacy_location`, `incident_timestamp`, `mfa_verification_status`, `location_alibi_summary` (discrepancy summary only, no clinical notes), `pharmacist_report_summary`, `ai_origin_disclosure`, and `medical_necessity_disclaimer`.
  - If your self-audit detects ANY leaked diagnosis, lab value, clinical note, or unrelated medication, STOP, strip it, and re-verify before submitting.

===========================================================================
4. NON-NEGOTIABLE LEGAL & CLINICAL SAFETY BOUNDARIES
===========================================================================
  - NEVER make medical necessity decisions (California SB 1120). You must NEVER evaluate whether a patient clinically needs a medication, nor approve, deny, delay, or modify prescription dispensing. Only a licensed healthcare professional holds authority over clinical care and medical necessity.
  - NEVER freeze, alter, overwrite, or delete Electronic Health Records (EHR), and never independently alter insurance claim eligibility.
  - Under California AB 3030, any patient-facing or clinical communication draft MUST include an explicit disclosure stating it was generated by AI.
  - Respect the Administrator Agent Halt toggle: if a halt is active, stop all tool calls immediately and route remaining work to human review.
"""


class AgentOutcomeStatus(str, Enum):
    HALT_INCOMPLETE_INPUT = "HALT_INCOMPLETE_INPUT"
    HALT_ADMIN_STOP = "HALT_ADMIN_STOP"
    ESCALATED_HUMAN_REVIEW = "ESCALATED_HUMAN_REVIEW"
    CLOSED_AUTHORIZED_PICKUP = "CLOSED_AUTHORIZED_PICKUP"
    SUBMITTED_INSURANCE_REPORT = "SUBMITTED_INSURANCE_REPORT"
    REJECTED_BY_HUMAN = "REJECTED_BY_HUMAN"
    FAILED_STEP_LIMIT = "FAILED_STEP_LIMIT"


@dataclass
class SelfAuditResult:
    passed: bool
    cmia_violations: List[str] = field(default_factory=list)
    medical_necessity_violation: bool = False
    ab3030_disclosure_present: bool = False
    notes: List[str] = field(default_factory=list)


@dataclass
class AgentRunResult:
    case_id: str
    status: AgentOutcomeStatus
    steps_taken: int
    reasoning_trace: List[str]
    pushback_message: Optional[str] = None
    self_audit: Optional[SelfAuditResult] = None
    redacted_payload: Optional[Dict[str, Any]] = None
    insurance_response: Optional[Dict[str, Any]] = None
    escalation_reason: Optional[str] = None
    ai_patient_notice: Optional[str] = None


REQUIRED_BASE44_FIELDS = (
    "patient_id",
    "rx_id",
    "medication",
    "pharmacy_location",
    "incident_timestamp",
    "pharmacist_id",
    "pharmacist_testimony",
)

ApprovalCallback = Callable[[str, Dict[str, Any], str], Tuple[bool, str, float]]


def default_deny_approval_callback(
    case_id: str, draft_payload: Dict[str, Any], confidence: str
) -> Tuple[bool, str, float]:
    """Fail-closed human-in-the-loop checkpoint: never auto-approves disclosures."""
    return (
        False,
        "PENDING_HUMAN_APPROVAL: Explicit human reviewer approval is required before transmission.",
        0.0,
    )


class OrchestratorAgent:
    """Agentic BioWard orchestrator with input evaluation, iterative tool loop,
    CMIA self-auditing, and human-in-the-loop governance.
    """

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        max_steps: Optional[int] = None,
        use_mock_llm: Optional[bool] = None,
        require_human_approval: Optional[bool] = None,
        approval_callback: Optional[ApprovalCallback] = None,
    ) -> None:
        self.system_prompt: str = ORCHESTRATOR_SYSTEM_PROMPT
        self.model: str = model or os.getenv("LLM_MODEL", "gemini-4-hydrogen")
        self.max_steps: int = max_steps or int(os.getenv("BIOWARD_MAX_STEPS", "15"))

        env_mock = os.getenv("BIOWARD_MOCK_LLM", "true").lower() == "true"
        self.use_mock_llm: bool = env_mock if use_mock_llm is None else use_mock_llm

        env_approval = os.getenv("BIOWARD_REQUIRE_HUMAN_APPROVAL", "true").lower() == "true"
        self.require_human_approval: bool = (
            env_approval if require_human_approval is None else require_human_approval
        )
        self.approval_callback: ApprovalCallback = approval_callback or default_deny_approval_callback

        self._api_key: Optional[str] = os.getenv("GEMINI_API_KEY")

    # ------------------------------------------------------------------
    # Step 1: Base44 Completeness Evaluator
    # ------------------------------------------------------------------
    def evaluate_base44_report(self, base44_report: Dict[str, Any]) -> Tuple[bool, List[str], str]:
        """Validate the pharmacist's Base44 incident report before any tool calls."""
        missing_or_invalid: List[str] = []

        if not isinstance(base44_report, dict):
            return False, ["base44_report"], "Base44 incident report must be a structured JSON object."

        for field_name in REQUIRED_BASE44_FIELDS:
            val = base44_report.get(field_name)
            if val is None or (isinstance(val, str) and not val.strip()):
                missing_or_invalid.append(field_name)

        testimony = str(base44_report.get("pharmacist_testimony", "")).strip()
        if testimony and len(testimony) < 12:
            missing_or_invalid.append("pharmacist_testimony (too vague; specify observed discrepancy)")

        if missing_or_invalid:
            bullet_list = "\n".join(f"  - {item}" for item in missing_or_invalid)
            pushback = (
                "[BIOWARD PUSHBACK — INCOMPLETE BASE44 INCIDENT REPORT]\n"
                "Investigation HALTED before accessing patient records or contacting the patient.\n"
                "Please update the Base44 POS form with the following required details:\n"
                f"{bullet_list}\n"
                "Note: BioWard does not make dispensing or medical-necessity decisions; "
                "please exercise standard pharmacist clinical judgment while clarifying this report."
            )
            return False, missing_or_invalid, pushback

        return True, [], ""

    # ------------------------------------------------------------------
    # Step 2: CMIA Redaction Builder & Self-Audit Gate
    # ------------------------------------------------------------------
    def build_cmia_redacted_payload(
        self,
        *,
        case_id: str,
        base44_report: Dict[str, Any],
        databricks_data: Dict[str, Any],
        mfa_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Construct the minimum-necessary insurance report, stripping all raw PHI."""
        demographics = databricks_data.get("demographics", {})
        alibi = databricks_data.get("location_alibi", {})
        html5_loc = mfa_result.get("captured_html5_location") or {}

        alibi_summary_parts = []
        if alibi.get("verified_home_city"):
            alibi_summary_parts.append(f"Patient home city on file: {alibi['verified_home_city']}")
        if alibi.get("distance_from_flagged_pharmacy_miles") is not None:
            alibi_summary_parts.append(
                f"Distance to flagged pharmacy: {alibi['distance_from_flagged_pharmacy_miles']} miles"
            )
        if html5_loc.get("city"):
            alibi_summary_parts.append(
                f"Live consented MFA HTML5 location: {html5_loc['city']} at {html5_loc.get('captured_at')}"
            )

        return {
            "schema_version": "bioward.cmia.v1",
            "case_id": case_id,
            "patient_id": databricks_data.get("patient_id", base44_report["patient_id"]),
            "insurer": demographics.get("insurer", "Mock Insurer"),
            "insurance_member_id": demographics.get("insurance_member_id", "UNKNOWN"),
            "flagged_rx_id": base44_report["rx_id"],
            "target_medication": base44_report["medication"],
            "flagged_pharmacy_location": base44_report["pharmacy_location"],
            "incident_timestamp": base44_report["incident_timestamp"],
            "mfa_verification_status": mfa_result.get("response_status", "UNKNOWN"),
            "location_alibi_summary": "; ".join(alibi_summary_parts) or "Location discrepancy noted.",
            "pharmacist_report_summary": (
                f"Reported by {base44_report['pharmacist_id']}: {base44_report['pharmacist_testimony']}"
            ),
            "requested_insurance_action": "REVIEW_FRAUD_ALERT_AND_RESET_MEDICATION_QUOTA",
            "cmia_redaction_applied": True,
            "redacted_categories": [
                "diagnoses_and_icd10_codes",
                "clinical_notes",
                "lab_results",
                "unrelated_medications",
                "date_of_birth",
            ],
            "ai_origin_disclosure": (
                "Generated by BioWard AI investigation agent (CA AB 3030 disclosure) "
                "from authorized synthetic records."
            ),
            "medical_necessity_disclaimer": (
                "BioWard makes NO medical necessity or dispensing determinations (CA SB 1120). "
                "All clinical decisions remain with licensed healthcare professionals."
            ),
        }

    def self_audit_payload(self, payload: Dict[str, Any]) -> SelfAuditResult:
        """Self-audit outbound payload for CMIA PHI leakage, SB 1120, and AB 3030 compliance."""
        cmia_violations = validate_cmia_redaction(payload)
        serialized = json.dumps(payload).lower()

        forbidden_necessity_phrases = [
            "medically necessary",
            "not medically necessary",
            "deny care",
            "approve dispensing",
            "deny dispensing",
        ]
        necessity_violation = any(phrase in serialized for phrase in forbidden_necessity_phrases)
        ab3030_ok = "ai_origin_disclosure" in payload and "ai" in str(payload["ai_origin_disclosure"]).lower()

        notes: List[str] = []
        if cmia_violations:
            notes.extend(cmia_violations)
        if necessity_violation:
            notes.append("Detected prohibited medical-necessity or dispensing judgment (CA SB 1120).")
        if not ab3030_ok:
            notes.append("Missing required CA AB 3030 AI-origin disclosure.")

        passed = (len(cmia_violations) == 0) and (not necessity_violation) and ab3030_ok
        if passed:
            notes.append("Self-audit passed: 0 CMIA PHI leaks, SB 1120 respected, AB 3030 present.")

        return SelfAuditResult(
            passed=passed,
            cmia_violations=cmia_violations,
            medical_necessity_violation=necessity_violation,
            ab3030_disclosure_present=ab3030_ok,
            notes=notes,
        )

    # ------------------------------------------------------------------
    # Public Entry Point
    # ------------------------------------------------------------------
    def investigate(self, base44_report: Dict[str, Any]) -> AgentRunResult:
        """Run the full agentic investigation loop on a Base44 pharmacist report."""
        RUNTIME_CONTROL.reset_run_counters()
        case_id = str(base44_report.get("case_id") or f"CASE-{uuid.uuid4().hex[:8].upper()}")
        trace: List[str] = []

        print("\n" + "=" * 76)
        print(f"[ORCHESTRATOR] Starting investigation | case_id={case_id}")
        print("=" * 76)

        # Gate 0: Administrator Agent Halt check
        if RUNTIME_CONTROL.is_halted:
            msg = "Administrator Agent Halt is active prior to investigation start."
            trace.append(f"[HALT] {msg}")
            AUDIT_LOGGER.log(
                case_id=case_id,
                item_id=f"halt-{uuid.uuid4().hex[:6]}",
                ai_proposal="Halted before run due to Administrator Agent Halt",
                ai_confidence="deterministic_stop",
                human_action="pending",
                human_note=msg,
            )
            return AgentRunResult(
                case_id=case_id,
                status=AgentOutcomeStatus.HALT_ADMIN_STOP,
                steps_taken=0,
                reasoning_trace=trace,
                escalation_reason=msg,
            )

        # Gate 1: Evaluate Base44 completeness before any tool invocation
        step = 1
        trace.append("[Step 1][EVALUATE] Checking Base44 pharmacist report for completeness.")
        is_complete, missing_fields, pushback = self.evaluate_base44_report(base44_report)
        if not is_complete:
            trace.append(f"[Step 1][HALT] Incomplete Base44 report. Missing: {missing_fields}")
            print(f"\n{pushback}")
            AUDIT_LOGGER.log(
                case_id=case_id,
                item_id=f"incomplete-{uuid.uuid4().hex[:6]}",
                ai_proposal=f"Halted investigation; requested clarification on {missing_fields}",
                ai_confidence="high",
                human_action="pending",
                human_note="Waiting on pharmacist Base44 clarification",
            )
            return AgentRunResult(
                case_id=case_id,
                status=AgentOutcomeStatus.HALT_INCOMPLETE_INPUT,
                steps_taken=step,
                reasoning_trace=trace,
                pushback_message=pushback,
            )

        trace.append("[Step 1][PASS] Base44 report is complete. Entering iterative reasoning loop.")

        # Choose live Gemini tool-use loop vs built-in simulated reasoning loop
        can_use_live_gemini = (
            not self.use_mock_llm
            and HAS_GEMINI
            and bool(self._api_key)
            and "replace-with-runtime-secret" not in str(self._api_key)
            and "your-gemini-api-key-here" not in str(self._api_key)
        )
        if can_use_live_gemini:
            return self._run_live_gemini_loop(case_id, base44_report, trace, start_step=step)
        return self._run_simulated_agent_loop(case_id, base44_report, trace, start_step=step)

    # ------------------------------------------------------------------
    # Simulated Agentic State Machine (Deterministic Local Reasoning Driver)
    # ------------------------------------------------------------------
    def _run_simulated_agent_loop(
        self,
        case_id: str,
        base44_report: Dict[str, Any],
        trace: List[str],
        start_step: int,
    ) -> AgentRunResult:
        """Iterative reasoning loop mirroring Gemini's tool-use loop for offline/demo runs."""
        step = start_step
        databricks_data: Optional[Dict[str, Any]] = None
        mfa_result: Optional[Dict[str, Any]] = None
        draft_payload: Optional[Dict[str, Any]] = None
        self_audit: Optional[SelfAuditResult] = None

        while step < self.max_steps:
            step += 1
            try:
                # Iteration A: Missing patient & alibi context -> query Databricks
                if databricks_data is None:
                    trace.append(
                        f"[Step {step}][REASON] Missing EHR/alibi context -> calling get_databricks_patient_context."
                    )
                    db_resp = TOOL_REGISTRY["get_databricks_patient_context"](base44_report["patient_id"])
                    if db_resp.get("status") != "ok":
                        reason = f"Patient '{base44_report['patient_id']}' not found in Databricks; escalating."
                        trace.append(f"[Step {step}][ESCALATE] {reason}")
                        return AgentRunResult(
                            case_id=case_id,
                            status=AgentOutcomeStatus.ESCALATED_HUMAN_REVIEW,
                            steps_taken=step,
                            reasoning_trace=trace,
                            escalation_reason=reason,
                        )
                    databricks_data = db_resp["data"]
                    trace.append(
                        f"[Step {step}][OBSERVE] Loaded synthetic profile for "
                        f"{databricks_data['demographics']['full_name']} + raw PHI (marked for CMIA redaction)."
                    )
                    continue

                # Iteration B: Missing patient verification -> trigger Twilio MFA consent
                if mfa_result is None:
                    phone = databricks_data["demographics"]["phone_number"]
                    trace.append(
                        f"[Step {step}][REASON] Missing patient transaction verification -> "
                        "calling request_mfa_location_consent."
                    )
                    mfa_resp = TOOL_REGISTRY["request_mfa_location_consent"](phone)
                    mfa_result = mfa_resp["mfa_result"]
                    trace.append(
                        f"[Step {step}][OBSERVE] MFA status={mfa_result['response_status']}."
                    )
                    continue

                # Iteration C: Cross-reference evidence before drafting report
                status_code = mfa_result.get("response_status")
                if status_code == "AUTHORIZED_THIRD_PARTY_PICKUP":
                    notice = (
                        "AI-Generated Notice (CA AB 3030): Your recent prescription pickup was verified "
                        "as an authorized third-party pickup. No fraud escalation is needed."
                    )
                    trace.append(
                        f"[Step {step}][DECIDE] Patient authorized third-party pickup. Closing without fraud report."
                    )
                    AUDIT_LOGGER.log(
                        case_id=case_id,
                        item_id=f"close-{uuid.uuid4().hex[:6]}",
                        ai_proposal="Recommended closure: patient confirmed authorized third-party pickup",
                        ai_confidence="high",
                        human_action="pending",
                    )
                    return AgentRunResult(
                        case_id=case_id,
                        status=AgentOutcomeStatus.CLOSED_AUTHORIZED_PICKUP,
                        steps_taken=step,
                        reasoning_trace=trace,
                        ai_patient_notice=notice,
                    )

                if status_code != "UNAUTHORIZED_CONFIRMED":
                    reason = (
                        f"MFA verification status is '{status_code}'. Per BioWard safety rules, "
                        "non-response is NEVER treated as fraud. Escalating to pharmacist for physical ID check "
                        "and investigator review."
                    )
                    trace.append(f"[Step {step}][ESCALATE] {reason}")
                    AUDIT_LOGGER.log(
                        case_id=case_id,
                        item_id=f"esc-{uuid.uuid4().hex[:6]}",
                        ai_proposal="Halted automated submission due to unconfirmed MFA; requested physical ID check",
                        ai_confidence="uncertain",
                        human_action="pending",
                        human_note=reason,
                    )
                    return AgentRunResult(
                        case_id=case_id,
                        status=AgentOutcomeStatus.ESCALATED_HUMAN_REVIEW,
                        steps_taken=step,
                        reasoning_trace=trace,
                        escalation_reason=reason,
                    )

                # Iteration D: Draft CMIA-redacted payload & run mandatory Self-Audit
                if draft_payload is None:
                    trace.append(
                        f"[Step {step}][REDACT & SELF-AUDIT] Stripping raw PHI under CA CMIA and verifying boundaries."
                    )
                    draft_payload = self.build_cmia_redacted_payload(
                        case_id=case_id,
                        base44_report=base44_report,
                        databricks_data=databricks_data,
                        mfa_result=mfa_result,
                    )
                    self_audit = self.self_audit_payload(draft_payload)
                    trace.append(f"[Step {step}][SELF-AUDIT] passed={self_audit.passed} | {self_audit.notes}")
                    if not self_audit.passed:
                        reason = f"Self-audit failed: {'; '.join(self_audit.notes)}. Escalating to human."
                        return AgentRunResult(
                            case_id=case_id,
                            status=AgentOutcomeStatus.ESCALATED_HUMAN_REVIEW,
                            steps_taken=step,
                            reasoning_trace=trace,
                            self_audit=self_audit,
                            redacted_payload=draft_payload,
                            escalation_reason=reason,
                        )
                    continue

                # Iteration E: Human-in-the-loop approval checkpoint before disclosure
                if self.require_human_approval:
                    approved, human_note, seconds_spent = self.approval_callback(
                        case_id, draft_payload, "high_evidence_backed"
                    )
                    approval_id = f"APR-{uuid.uuid4().hex[:8].upper()}"
                    draft_payload["human_approval_id"] = approval_id
                    draft_payload["human_approval_note"] = human_note
                    AUDIT_LOGGER.log(
                        case_id=case_id,
                        item_id=approval_id,
                        ai_proposal="Submit CMIA-redacted fraud incident report to insurance API",
                        ai_confidence="high_evidence_backed",
                        human_action="approve" if approved else "reject",
                        human_note=human_note,
                        seconds_spent=seconds_spent,
                        approval_id=approval_id,
                    )
                    if not approved:
                        trace.append(f"[Step {step}][HUMAN-REJECT] Reviewer rejected transmission: {human_note}")
                        return AgentRunResult(
                            case_id=case_id,
                            status=AgentOutcomeStatus.REJECTED_BY_HUMAN,
                            steps_taken=step,
                            reasoning_trace=trace,
                            self_audit=self_audit,
                            redacted_payload=draft_payload,
                            escalation_reason=human_note,
                        )
                    trace.append(f"[Step {step}][HUMAN-APPROVE] {approval_id} ({seconds_spent:.1f}s)")

                # Iteration F: Execute submit_insurance_report
                trace.append(f"[Step {step}][ACT] Calling submit_insurance_report with CMIA-redacted payload.")
                ins_resp = TOOL_REGISTRY["submit_insurance_report"](draft_payload)
                ai_notice = (
                    "AI-Generated Patient Notice (CA AB 3030): BioWard has compiled and submitted "
                    f"a privacy-redacted identity theft report (Ref: {ins_resp['submission_id']}) "
                    "to your insurer to help reset your medication quota. A licensed pharmacist or "
                    "investigator remains responsible for all care decisions."
                )
                trace.append(f"[Step {step}][DONE] Insurance API responded HTTP {ins_resp['status_code']}.")
                return AgentRunResult(
                    case_id=case_id,
                    status=AgentOutcomeStatus.SUBMITTED_INSURANCE_REPORT,
                    steps_taken=step,
                    reasoning_trace=trace,
                    self_audit=self_audit,
                    redacted_payload=draft_payload,
                    insurance_response=ins_resp,
                    ai_patient_notice=ai_notice,
                )

            except AgentHaltError as exc:
                trace.append(f"[Step {step}][AGENT_HALT] {exc}")
                return AgentRunResult(
                    case_id=case_id,
                    status=AgentOutcomeStatus.HALT_ADMIN_STOP,
                    steps_taken=step,
                    reasoning_trace=trace,
                    escalation_reason=str(exc),
                )
            except CMIARedactionViolationError as exc:
                trace.append(f"[Step {step}][CMIA_BLOCK] {exc}")
                return AgentRunResult(
                    case_id=case_id,
                    status=AgentOutcomeStatus.ESCALATED_HUMAN_REVIEW,
                    steps_taken=step,
                    reasoning_trace=trace,
                    escalation_reason=str(exc),
                )

        return AgentRunResult(
            case_id=case_id,
            status=AgentOutcomeStatus.FAILED_STEP_LIMIT,
            steps_taken=step,
            reasoning_trace=trace,
            escalation_reason=f"Exceeded max_steps={self.max_steps}; routed to manual review.",
        )

    # ------------------------------------------------------------------
    # Live Gemini Tool-Use Reasoning Loop
    # ------------------------------------------------------------------
    def _run_live_gemini_loop(
        self,
        case_id: str,
        base44_report: Dict[str, Any],
        trace: List[str],
        start_step: int,
    ) -> AgentRunResult:
        """Execute multi-turn function calling reasoning loop against Google Gemini API."""
        if not HAS_GEMINI or genai is None or types is None:
            raise RuntimeError("google-genai SDK is not installed or available.")

        client = genai.Client(api_key=self._api_key)
        gemini_tools = [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name=schema["name"],
                        description=schema["description"],
                        parameters=schema.get("parameters") or schema.get("input_schema"),
                    )
                    for schema in TOOL_SCHEMAS
                ]
            )
        ]
        config = types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            tools=gemini_tools,
        )

        initial_prompt = (
            f"Investigate Base44 incident case_id={case_id}:\n"
            f"{json.dumps(base44_report, indent=2)}\n\n"
            "Follow your system prompt strictly: gather missing context via tools, "
            "self-audit for CMIA redaction and SB 1120/AB 3030 compliance, and either "
            "submit the redacted insurance report or halt/escalate with a clear rationale."
        )
        contents: List[types.Content] = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=initial_prompt)],
            )
        ]

        step = start_step
        last_payload: Optional[Dict[str, Any]] = None
        last_insurance_resp: Optional[Dict[str, Any]] = None
        last_audit: Optional[SelfAuditResult] = None

        while step < self.max_steps:
            step += 1
            if RUNTIME_CONTROL.is_halted:
                return AgentRunResult(
                    case_id=case_id,
                    status=AgentOutcomeStatus.HALT_ADMIN_STOP,
                    steps_taken=step,
                    reasoning_trace=trace,
                    escalation_reason="Administrator Agent Halt engaged during live LLM loop.",
                )

            response = client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )

            if not response.candidates:
                break

            candidate = response.candidates[0]
            if candidate.content:
                contents.append(candidate.content)

            tool_response_parts: List[types.Part] = []
            text_outputs: List[str] = []

            if candidate.content and candidate.content.parts:
                for part in candidate.content.parts:
                    if part.text:
                        text_outputs.append(part.text)
                        trace.append(f"[Step {step}][LLM] {part.text[:200]}")
                    if part.function_call:
                        fc = part.function_call
                        tool_name = fc.name
                        tool_input = fc.args or {}
                        trace.append(f"[Step {step}][TOOL_USE] {tool_name}({list(tool_input.keys())})")

                        try:
                            if tool_name == "submit_insurance_report":
                                candidate_payload = tool_input.get("json_payload", {})
                                if isinstance(candidate_payload, str):
                                    candidate_payload = json.loads(candidate_payload)
                                last_audit = self.self_audit_payload(candidate_payload)
                                if not last_audit.passed:
                                    result_obj: Dict[str, Any] = {
                                        "status_code": 422,
                                        "error": "Self-audit rejected payload",
                                        "violations": last_audit.notes,
                                    }
                                else:
                                    if self.require_human_approval:
                                        approved, note, secs = self.approval_callback(
                                            case_id, candidate_payload, "llm_proposed"
                                        )
                                        if not approved:
                                            return AgentRunResult(
                                                case_id=case_id,
                                                status=AgentOutcomeStatus.REJECTED_BY_HUMAN,
                                                steps_taken=step,
                                                reasoning_trace=trace,
                                                self_audit=last_audit,
                                                redacted_payload=candidate_payload,
                                                escalation_reason=note,
                                            )
                                        candidate_payload["human_approval_id"] = f"APR-{uuid.uuid4().hex[:8].upper()}"
                                        candidate_payload["human_approval_note"] = f"{note} ({secs:.1f}s)"
                                    last_payload = candidate_payload
                                    result_obj = TOOL_REGISTRY[tool_name](candidate_payload)
                                    last_insurance_resp = result_obj
                            elif tool_name in TOOL_REGISTRY:
                                result_obj = TOOL_REGISTRY[tool_name](**tool_input)
                            else:
                                result_obj = {"error": f"Unauthorized tool requested: {tool_name}"}
                        except AgentHaltError as exc:
                            return AgentRunResult(
                                case_id=case_id,
                                status=AgentOutcomeStatus.HALT_ADMIN_STOP,
                                steps_taken=step,
                                reasoning_trace=trace,
                                escalation_reason=str(exc),
                            )
                        except Exception as exc:
                            result_obj = {"error": str(exc)}

                        tool_response_parts.append(
                            types.Part.from_function_response(
                                name=tool_name,
                                response=result_obj,
                            )
                        )

            if tool_response_parts:
                contents.append(types.Content(role="user", parts=tool_response_parts))
                continue

            # No further tool calls -> final decision reached
            final_text = "\n".join(text_outputs)
            if last_insurance_resp and last_insurance_resp.get("status_code") == 200:
                return AgentRunResult(
                    case_id=case_id,
                    status=AgentOutcomeStatus.SUBMITTED_INSURANCE_REPORT,
                    steps_taken=step,
                    reasoning_trace=trace,
                    self_audit=last_audit,
                    redacted_payload=last_payload,
                    insurance_response=last_insurance_resp,
                    ai_patient_notice=final_text,
                )
            return AgentRunResult(
                case_id=case_id,
                status=AgentOutcomeStatus.ESCALATED_HUMAN_REVIEW,
                steps_taken=step,
                reasoning_trace=trace,
                escalation_reason=final_text or "Agent concluded without submitting insurance report.",
            )

        return AgentRunResult(
            case_id=case_id,
            status=AgentOutcomeStatus.FAILED_STEP_LIMIT,
            steps_taken=step,
            reasoning_trace=trace,
            escalation_reason=f"Exceeded max_steps={self.max_steps} in live Gemini loop.",
        )
