"""Minimal FastAPI backend wrapping the existing BioWard OrchestratorAgent."""

import uuid
from typing import Any, Dict, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, status
from pydantic import BaseModel, Field

from src.agents import AgentOutcomeStatus, OrchestratorAgent
from src.auth import AuthenticatedUser, require_roles
from src.storage import BioWardStorage
from src.tools import AgentHaltError, RUNTIME_CONTROL, submit_insurance_report


class CaseCreateRequest(BaseModel):
    case_id: Optional[str] = None
    patient_id: Optional[str] = None
    phone_number: Optional[str] = None
    medication: Optional[str] = None
    pharmacy_location: Optional[str] = None
    pharmacist_note: Optional[str] = None
    extra: Dict[str, Any] = Field(default_factory=dict)

    def to_base44_report(self) -> Dict[str, Any]:
        report: Dict[str, Any] = dict(self.extra)
        if self.case_id is not None:
            report["case_id"] = self.case_id
        if self.patient_id is not None:
            report["patient_id"] = self.patient_id
        if self.phone_number is not None:
            report["phone_number"] = self.phone_number
        if self.medication is not None:
            report["medication"] = self.medication
        if self.pharmacy_location is not None:
            report["pharmacy_location"] = self.pharmacy_location
        if self.pharmacist_note is not None:
            report["pharmacist_note"] = self.pharmacist_note
        return report


class CaseDecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]
    note: str = Field(..., min_length=1, max_length=1000)


class HaltRequest(BaseModel):
    halted: bool
    reason: str = Field(default="Administrator emergency halt", min_length=1, max_length=500)


def _sync_runtime_halt(storage: BioWardStorage) -> None:
    halt_state = storage.get_halt_state()
    if halt_state["halted"]:
        RUNTIME_CONTROL.trigger_halt(halt_state["reason"] or "Persisted Administrator Agent Halt")
    else:
        RUNTIME_CONTROL._halted = False
        RUNTIME_CONTROL.halt_reason = ""


def create_app(db_path: Optional[str] = None) -> FastAPI:
    app = FastAPI(title="BioWard API", version="0.1.0")
    storage = BioWardStorage(db_path=db_path)
    _sync_runtime_halt(storage)

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "agent_halted": RUNTIME_CONTROL.is_halted}

    @app.post("/cases", status_code=status.HTTP_201_CREATED)
    def create_case(
        payload: CaseCreateRequest,
        user: AuthenticatedUser = Depends(require_roles("analyst", "reviewer", "admin")),
    ) -> Dict[str, Any]:
        _sync_runtime_halt(storage)
        report = payload.to_base44_report()
        agent = OrchestratorAgent(require_human_approval=True)
        result = agent.investigate(report)

        persisted_status = result.status.value
        if (
            result.status == AgentOutcomeStatus.REJECTED_BY_HUMAN
            and result.escalation_reason
            and result.escalation_reason.startswith("PENDING_HUMAN_APPROVAL:")
        ):
            persisted_status = "PENDING_HUMAN_APPROVAL"

        self_audit_dict = (
            {
                "passed": result.self_audit.passed,
                "notes": result.self_audit.notes,
            }
            if result.self_audit
            else None
        )

        storage.save_case(
            case_id=result.case_id,
            report=report,
            status=persisted_status,
            steps_taken=result.steps_taken,
            reasoning_trace=result.reasoning_trace,
            self_audit=self_audit_dict,
            redacted_payload=result.redacted_payload,
            escalation_reason=result.escalation_reason,
        )
        storage.append_audit_log(
            case_id=result.case_id,
            item_id=f"case-{uuid.uuid4().hex[:8]}",
            actor=user.user_id,
            action="case_created",
            details={"status": persisted_status, "steps_taken": result.steps_taken},
        )
        return storage.get_case(result.case_id)  # type: ignore[return-value]

    @app.get("/cases/{case_id}")
    def get_case(
        case_id: str,
        user: AuthenticatedUser = Depends(require_roles("analyst", "reviewer", "admin")),
    ) -> Dict[str, Any]:
        case = storage.get_case(case_id)
        if case is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found.")
        case["approvals"] = storage.get_approvals_for_case(case_id)
        return case

    @app.post("/cases/{case_id}/decision")
    def decide_case(
        case_id: str,
        body: CaseDecisionRequest,
        user: AuthenticatedUser = Depends(require_roles("reviewer", "admin")),
    ) -> Dict[str, Any]:
        _sync_runtime_halt(storage)
        case = storage.get_case(case_id)
        if case is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found.")

        if case["status"] not in ("PENDING_HUMAN_APPROVAL", "ESCALATED_HUMAN_REVIEW"):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Case is in status '{case['status']}' and cannot be decided.",
            )

        approval_id = f"APR-{uuid.uuid4().hex[:8].upper()}"

        if body.decision == "reject":
            storage.record_approval(
                approval_id=approval_id,
                case_id=case_id,
                action="reject",
                reviewer_id=user.user_id,
                note=body.note,
            )
            storage.update_case_status(
                case_id=case_id,
                status=AgentOutcomeStatus.REJECTED_BY_HUMAN.value,
                escalation_reason=body.note,
            )
            storage.append_audit_log(
                case_id=case_id,
                item_id=approval_id,
                actor=user.user_id,
                action="human_reject",
                details={"note": body.note},
            )
            return storage.get_case(case_id)  # type: ignore[return-value]

        if RUNTIME_CONTROL.is_halted:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot submit external disclosure while Administrator Agent Halt is active.",
            )

        redacted_payload = case.get("redacted_payload")
        if not redacted_payload:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Case has no CMIA-redacted payload ready for submission.",
            )

        redacted_payload = dict(redacted_payload)
        redacted_payload["human_approval_id"] = approval_id
        redacted_payload["human_approval_note"] = body.note

        try:
            submission_resp = submit_insurance_report(redacted_payload)
        except AgentHaltError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))

        if submission_resp.get("status_code") != 200:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=submission_resp.get("error", "Submission rejected by CMIA redaction gate."),
            )

        storage.record_approval(
            approval_id=approval_id,
            case_id=case_id,
            action="approve",
            reviewer_id=user.user_id,
            note=body.note,
        )
        storage.update_case_status(
            case_id=case_id,
            status=AgentOutcomeStatus.SUBMITTED_INSURANCE_REPORT.value,
            escalation_reason=None,
        )
        storage.append_audit_log(
            case_id=case_id,
            item_id=approval_id,
            actor=user.user_id,
            action="human_approve_and_submit",
            details={"note": body.note, "submission_status": submission_resp.get("status_code")},
        )
        return storage.get_case(case_id)  # type: ignore[return-value]

    @app.get("/audit-logs")
    def list_audit_logs(
        case_id: Optional[str] = Query(default=None),
        user: AuthenticatedUser = Depends(require_roles("analyst", "reviewer", "admin")),
    ) -> Dict[str, Any]:
        logs = storage.get_audit_logs(case_id=case_id)
        return {"count": len(logs), "logs": logs}

    @app.get("/admin/halt")
    def get_halt_status(
        user: AuthenticatedUser = Depends(require_roles("analyst", "reviewer", "admin")),
    ) -> Dict[str, Any]:
        _sync_runtime_halt(storage)
        return storage.get_halt_state()

    @app.post("/admin/halt")
    def set_halt_status(
        body: HaltRequest,
        user: AuthenticatedUser = Depends(require_roles("admin")),
    ) -> Dict[str, Any]:
        if body.halted:
            RUNTIME_CONTROL.trigger_halt(body.reason)
        else:
            RUNTIME_CONTROL._halted = False
            RUNTIME_CONTROL.halt_reason = ""

        storage.set_halt_state(halted=body.halted, reason=body.reason, actor=user.user_id)
        storage.append_audit_log(
            case_id="SYSTEM",
            item_id=f"halt-{uuid.uuid4().hex[:8]}",
            actor=user.user_id,
            action="admin_halt_activated" if body.halted else "admin_halt_deactivated",
            details={"halted": body.halted, "reason": body.reason},
        )
        return storage.get_halt_state()

    return app


app = create_app()
