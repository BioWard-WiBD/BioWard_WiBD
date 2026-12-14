"""Signed assertion authentication and RBAC for BioWard FastAPI endpoints.

Replay limitation:
    Short-lived HMAC-SHA256 assertions limit the window of exposure via `exp`
    and `iat` validation, but this implementation does not maintain a server-side
    nonce/jti replay cache. Within an assertion's validity window, replay is
    mitigated only by short TTLs and HTTPS transport.
"""

import base64
import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Optional

from fastapi import Depends, Header, HTTPException, status

ROLE_ADMINISTRATOR = "ADMINISTRATOR"
ROLE_PHARMACIST = "PHARMACIST"
ROLE_PATIENT = "PATIENT"

VALID_ROLES: FrozenSet[str] = frozenset({
    ROLE_ADMINISTRATOR,
    ROLE_PHARMACIST,
    ROLE_PATIENT,
})

DEFAULT_AUDIENCE = "bioward-api"
MAX_ASSERTION_TTL_SECONDS = 600
CLOCK_SKEW_SECONDS = 30


@dataclass(frozen=True)
class AuthenticatedUser:
    user_id: str
    role: str
    pharmacy_id: Optional[str] = None


def _get_assertion_secret() -> str:
    """Load the HMAC-SHA256 assertion signing secret from the environment."""
    secret = os.getenv("BIOWARD_ASSERTION_SECRET")
    if not secret or not secret.strip():
        raise RuntimeError(
            "Missing or empty required authentication environment variable: BIOWARD_ASSERTION_SECRET"
        )
    return secret.strip()


def _get_expected_audience() -> str:
    return os.getenv("BIOWARD_ASSERTION_AUDIENCE", DEFAULT_AUDIENCE).strip() or DEFAULT_AUDIENCE


def validate_auth_configuration() -> None:
    """Validate that required authentication configuration is present at startup."""
    _get_assertion_secret()


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def _verify_signed_assertion(token: str) -> AuthenticatedUser:
    parts = token.split(".")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed authentication assertion.",
        )

    payload_b64, sig_b64 = parts
    secret = _get_assertion_secret().encode("utf-8")
    expected_sig = hmac.new(secret, payload_b64.encode("ascii"), hashlib.sha256).digest()

    try:
        provided_sig = _b64url_decode(sig_b64)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed assertion signature.",
        )

    if not hmac.compare_digest(provided_sig, expected_sig):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid assertion signature.",
        )

    try:
        payload: Dict[str, Any] = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed assertion payload.",
        )

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed assertion payload.",
        )

    sub = payload.get("sub")
    role = payload.get("role")
    aud = payload.get("aud")
    iat = payload.get("iat")
    exp = payload.get("exp")
    pharmacy_id = payload.get("pharmacy_id")

    if not isinstance(sub, str) or not sub.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid assertion subject (sub).",
        )

    if aud != _get_expected_audience():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid assertion audience.",
        )

    if not isinstance(iat, (int, float)) or not isinstance(exp, (int, float)):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid assertion timestamps.",
        )

    now = time.time()
    if iat > now + CLOCK_SKEW_SECONDS:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Assertion issued-at time is in the future.",
        )
    if exp <= now:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Assertion has expired.",
        )
    if exp - iat > MAX_ASSERTION_TTL_SECONDS:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Assertion lifetime exceeds maximum allowed TTL.",
        )

    if not isinstance(role, str) or not role.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid assertion role.",
        )

    normalized_role = role.strip().upper()
    if normalized_role not in VALID_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Unknown role '{role.strip()}'.",
        )

    clean_pharmacy_id = (
        pharmacy_id.strip() if isinstance(pharmacy_id, str) and pharmacy_id.strip() else None
    )

    return AuthenticatedUser(
        user_id=sub.strip(),
        role=normalized_role,
        pharmacy_id=clean_pharmacy_id,
    )


def get_current_user(
    x_bioward_assertion: Optional[str] = Header(default=None, alias="X-BioWard-Assertion"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> AuthenticatedUser:
    """Authenticate caller via short-lived HMAC-SHA256 signed assertion."""
    token: Optional[str] = x_bioward_assertion
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication assertion.",
        )

    return _verify_signed_assertion(token.strip())


def require_roles(*allowed_roles: str):
    """Dependency factory enforcing role-based access control."""

    def _checker(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
        if user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role}' is not authorized for this action.",
            )
        return user

    return _checker
