"""Role-based authentication for BioWard FastAPI endpoints."""

import hmac
import os
from dataclasses import dataclass
from typing import Dict, Optional

from fastapi import Depends, Header, HTTPException, status


@dataclass(frozen=True)
class AuthenticatedUser:
    user_id: str
    role: str


def _get_token_registry() -> Dict[str, AuthenticatedUser]:
    """Load synthetic/test role tokens from environment variables."""
    return {
        os.getenv("BIOWARD_ADMIN_TOKEN", "test-admin-token"): AuthenticatedUser(
            user_id="admin-1", role="admin"
        ),
        os.getenv("BIOWARD_REVIEWER_TOKEN", "test-reviewer-token"): AuthenticatedUser(
            user_id="reviewer-1", role="reviewer"
        ),
        os.getenv("BIOWARD_ANALYST_TOKEN", "test-analyst-token"): AuthenticatedUser(
            user_id="analyst-1", role="analyst"
        ),
    }


def get_current_user(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> AuthenticatedUser:
    """Authenticate caller via X-API-Key or Bearer token."""
    token: Optional[str] = x_api_key
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication credentials.",
        )

    for expected_token, user in _get_token_registry().items():
        if hmac.compare_digest(token, expected_token):
            return user

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid authentication credentials.",
    )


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
