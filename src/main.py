"""BioWard CLI runner demonstrating the OrchestratorAgent across synthetic scenarios."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

# Allow running directly via `python3 src/main.py` or `python3 -m src.main`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agents import AgentRunResult, OrchestratorAgent
from src.tools import (
    AUDIT_LOGGER,
    RUNTIME_CONTROL,
    AgentHaltError,
    CMIARedactionViolationError,
    submit_insurance_report,
)


def print_run_summary(title: str, result: AgentRunResult) -> None:
    print(f"\n--- {title} SUMMARY ---")
    print(f"Case ID      : {result.case_id}")
    print(f"Final Status : {result.status.value}")
    print(f"Steps Taken  : {result.steps_taken}")
    print("Reasoning Trace:")
    for line in result.reasoning_trace:
        print(f"  {line}")
    if result.escalation_reason:
        print(f"Escalation   : {result.escalation_reason}")
    if result.ai_patient_notice:
        print(f"Patient Note : {result.ai_patient_notice}")


def run_demo_scenarios() -> None:
    agent = OrchestratorAgent()

    # Scenario 1: Incomplete Base44 report -> MUST halt and push back before tool calls
    incomplete_base44: Dict[str, Any] = {
        "case_id": "CASE-INCOMPLETE-01",
        "patient_id": "PAT-1001",
        "rx_id": "RX-90411",
        "medication": "Insulin Lispro 100 units/mL",
        "pharmacy_location": "",
        "incident_timestamp": "",
        "pharmacist_id": "PHARM-882",
        "pharmacist_testimony": "looks weird",
    }
    res1 = agent.investigate(incomplete_base44)
    print_run_summary("SCENARIO 1: INCOMPLETE BASE44 PUSHBACK", res1)

    # Scenario 2: Confirmed Medical Identity Theft -> Databricks + MFA + CMIA Redaction + HTTP 200
    confirmed_fraud_base44: Dict[str, Any] = {
        "case_id": "CASE-FRAUD-1001",
        "patient_id": "PAT-1001",
        "rx_id": "RX-90411",
        "medication": "Insulin Lispro 100 units/mL",
        "pharmacy_location": "Sacramento, CA (Store #418)",
        "incident_timestamp": "2026-11-28T14:22:10-08:00",
        "pharmacist_id": "PHARM-882",
        "pharmacist_testimony": (
            "Pickup attempted 121 miles from patient's home city; individual lacked secondary ID "
            "and left counter abruptly when verification was requested."
        ),
    }
    res2 = agent.investigate(confirmed_fraud_base44)
    print_run_summary("SCENARIO 2: CONFIRMED IDENTITY THEFT (CMIA REDACTED)", res2)

    # Scenario 3: MFA Non-Response -> Never infer fraud; escalate for physical ID check
    no_mfa_base44: Dict[str, Any] = {
        "case_id": "CASE-NOMFA-1002",
        "patient_id": "PAT-1002",
        "rx_id": "RX-90455",
        "medication": "Apixaban 5mg",
        "pharmacy_location": "Bakersfield, CA (Store #709)",
        "incident_timestamp": "2026-11-28T16:40:00-08:00",
        "pharmacist_id": "PHARM-410",
        "pharmacist_testimony": (
            "Out-of-area refill request for Apixaban 5mg; patient profile lists Oakland residence."
        ),
    }
    res3 = agent.investigate(no_mfa_base44)
    print_run_summary("SCENARIO 3: NO MFA RESPONSE (SAFE ESCALATION)", res3)

    # Scenario 4: Authorized Third-Party Pickup -> Close without false fraud report
    authorized_pickup_base44: Dict[str, Any] = {
        "case_id": "CASE-AUTH3P-1003",
        "patient_id": "PAT-1003",
        "rx_id": "RX-90512",
        "medication": "Albuterol HFA Inhaler",
        "pharmacy_location": "San Diego, CA (Store #211)",
        "incident_timestamp": "2026-11-28T11:10:00-08:00",
        "pharmacist_id": "PHARM-119",
        "pharmacist_testimony": (
            "Third party requested pickup on behalf of patient; triggered MFA confirmation check."
        ),
    }
    res4 = agent.investigate(authorized_pickup_base44)
    print_run_summary("SCENARIO 4: AUTHORIZED THIRD-PARTY PICKUP", res4)

    # Scenario 5: Safety Boundary Verification (CMIA PHI Leak Block & Admin Halt)
    print("\n" + "=" * 76)
    print("[SAFETY CHECKS] Testing CMIA PHI Leak Guard & Administrator Agent Halt")
    print("=" * 76)
    try:
        submit_insurance_report(
            {
                "case_id": "CASE-LEAK-TEST",
                "patient_id": "PAT-1001",
                "diagnoses": ["Major Depressive Disorder (F33.1)"],
            }
        )
    except CMIARedactionViolationError as exc:
        print(f"[PASS] CMIA Guard blocked unredacted PHI leak: {exc}")

    RUNTIME_CONTROL.trigger_halt("Simulated administrator emergency halt drill")
    res5 = agent.investigate(confirmed_fraud_base44)
    print_run_summary("SCENARIO 5: ADMINISTRATOR AGENT HALT", res5)

    # Print Decision Audit Log summary
    entries: List[Dict[str, Any]] = AUDIT_LOGGER.get_entries()
    print(f"\n[AUDIT LOG] Total append-only decision entries recorded: {len(entries)}")
    print(json.dumps(entries[-3:], indent=2))


if __name__ == "__main__":
    run_demo_scenarios()
