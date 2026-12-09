from typing import Literal, Protocol

from pydantic import BaseModel, Field

Role = Literal["mitarbeiter", "projektleitung"]

# Highest clearance first: if a user holds multiple App Roles in Entra,
# they receive the highest clearance they are explicitly assigned.
ROLE_PRIORITY: tuple[Role, ...] = ("projektleitung", "mitarbeiter")


class UserContext(BaseModel):
    """Verified caller identity attached to a request by the auth dependency"""

    subject: str
    name: str
    role: Role
    roles: list[str] = Field(default_factory=list)
    auth_mode: Literal["demo", "entra"]


class AuthError(Exception):
    """Base auth failure carrying a safe HTTP status code and client message."""

    status_code: int = 401

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class AuthenticationError(AuthError):
    """Caller identity could not be verified (missing, expired or invalid token)"""

    status_code = 401


class AuthorizationError(AuthError):
    """Caller identity is valid, but lacks an allowed App Role (fail closed)."""

    status_code = 403


class TokenVerifier(Protocol):
    async def verify(self, token: str) -> UserContext: ...
