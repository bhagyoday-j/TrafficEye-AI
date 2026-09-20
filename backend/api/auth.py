"""Authentication and role gate for the dashboard API.

The prototype ships a single credential set configured through the environment,
because the brief's officer/admin workflow only needs an authenticated reviewer to
exist - not a full identity provider. Every value is overridable:

    ADMIN_EMAIL      default admin@traficeye.local
    ADMIN_PASSWORD   default traficeye-admin
    ADMIN_NAME       default Traffic Control Admin
    JWT_SECRET       default change-me-in-development only

Tokens are HMAC-signed JSON (no third-party dependency). When this platform is
connected to a government identity provider, only :func:`current_user` has to be
replaced - the routers already depend on it.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])

bearer = HTTPBearer(auto_error=False)

#: Roles from the brief. ``super_admin`` is the only one that manages accounts.
ROLES = ("super_admin", "traffic_officer", "analyst")

TOKEN_TTL_SECONDS = 8 * 60 * 60


class LoginRequest(BaseModel):
    email: str
    password: str


def _secret() -> bytes:
    return os.getenv("JWT_SECRET", "change-me-in-development").encode("utf-8")


def admin_email() -> str:
    return os.getenv("ADMIN_EMAIL", "admin@traficeye.local")


def _admin_password() -> str:
    return os.getenv("ADMIN_PASSWORD", "traficeye-admin")


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def create_token(email: str, role: str) -> tuple[str, int]:
    """Return ``(token, expires_in_seconds)`` for an authenticated account."""
    header = {"alg": "HS256", "typ": "JWT"}
    now = int(time.time())
    claims = {"sub": email, "role": role, "iat": now, "exp": now + TOKEN_TTL_SECONDS}
    signing_input = f"{_b64(json.dumps(header, separators=(',', ':')).encode())}.{_b64(json.dumps(claims, separators=(',', ':')).encode())}"
    signature = hmac.new(_secret(), signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{_b64(signature)}", TOKEN_TTL_SECONDS


def decode_token(token: str) -> dict[str, Any]:
    """Verify the signature and expiry, returning the claims."""
    try:
        header, claims, signature = token.split(".")
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed token") from exc

    signing_input = f"{header}.{claims}"
    expected = hmac.new(_secret(), signing_input.encode("ascii"), hashlib.sha256).digest()
    try:
        provided = _unb64(signature)
    except Exception as exc:  # noqa: BLE001 - any decode failure is a bad token
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed token") from exc
    if not hmac.compare_digest(expected, provided):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token signature")

    try:
        payload = json.loads(_unb64(claims))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed token payload") from exc

    if int(payload.get("exp", 0)) < int(time.time()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired")
    return payload


def _user_payload(email: str) -> dict[str, Any]:
    return {
        "id": hashlib.sha256(email.encode()).hexdigest()[:12],
        "email": email,
        "full_name": os.getenv("ADMIN_NAME", "Traffic Control Admin"),
        "role": os.getenv("ADMIN_ROLE", "super_admin"),
        "is_active": True,
        "last_login_at": None,
    }


@router.post("/login")
def login(body: LoginRequest) -> dict:
    """Issue a token for the configured dashboard account."""
    email = body.email.strip().lower()
    expected_email = admin_email().strip().lower()
    if email != expected_email or not hmac.compare_digest(body.password, _admin_password()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")

    user = _user_payload(expected_email)
    token, expires_in = create_token(expected_email, user["role"])
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in_minutes": expires_in // 60,
        "user": user,
    }


def current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> dict[str, Any]:
    """FastAPI dependency resolving the caller, or 401 when unauthenticated."""
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    claims = decode_token(credentials.credentials)
    user = _user_payload(str(claims.get("sub", "")))
    user["role"] = str(claims.get("role") or user["role"])
    return user


def require_role(*roles: str):
    """Dependency factory enforcing the brief's RBAC on a route."""

    def dependency(user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
        if roles and user.get("role") not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Requires one of: {', '.join(roles)}",
            )
        return user

    return dependency


@router.get("/me")
def me(user: dict[str, Any] = Depends(current_user)) -> dict:
    """The signed-in account, used by the dashboard to restore a session."""
    return user
