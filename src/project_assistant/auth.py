import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from functools import lru_cache
from typing import Annotated, Any, Literal, Protocol

import httpx
import jwt
from fastapi import Depends, Header, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from project_assistant.config import Settings, get_settings

logger = logging.getLogger(__name__)

Role = Literal["mitarbeiter", "projektleitung"]

# Highest clearance first: if a user holds multiple App Roles in Entra,
# they receive the highest clearance they are explicitly assigned.
ROLE_PRIORITY: tuple[Role, ...] = ("projektleitung", "mitarbeiter")

JwksFetcher = Callable[[str], Awaitable[dict[str, Any]]]

_bearer_scheme = HTTPBearer(auto_error=False)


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


def resolve_role(raw_roles: object) -> Role:
    """Map the JWT 'roles' claim to an internal clearance role (fail closed)."""
    if not isinstance(raw_roles, list):
        raise AuthorizationError("User does not have an assigned application role.")

    assigned = {role for role in raw_roles if isinstance(role, str)}
    for candidate in ROLE_PRIORITY:
        if candidate in assigned:
            return candidate

    raise AuthorizationError("User does not have an assigned application role.")


async def _default_fetch_jwks(jwks_uri: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=5.0) as client:
        response = await client.get(jwks_uri)
        response.raise_for_status()
        data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get("keys"), list):
        raise TypeError("JWKS response is missing a 'keys' list.")
    return data


def _parse_jwks_keys(jwks: dict[str, Any]) -> dict[str, Any]:
    keys: dict[str, Any] = {}
    for entry in jwks.get("keys", []):
        if not isinstance(entry, dict):
            continue
        kid = entry.get("kid")
        if not isinstance(kid, str) or not kid or entry.get("kty") != "RSA":
            continue
        try:
            keys[kid] = jwt.PyJWK.from_dict(entry, algorithm="RS256").key
        except jwt.PyJWKError:
            logger.warning("Skipping invalid JWK entry for kid=%s", kid)
    return keys


class JwksTokenVerifier:
    """Verifies RS256 OIDC/Entra ID Access Tokens against a cached JWKS endpoint."""

    def __init__(
        self,
        *,
        issuer: str,
        audience: str,
        jwks_uri: str,
        required_scope: str | None = "access_as_user",
        cache_ttl_s: float = 3600.0,
        min_refresh_interval_s: float = 30.0,
        jwks_fetcher: JwksFetcher | None = None,
    ) -> None:
        self._issuer = issuer
        self._audience = audience
        self._jwks_uri = jwks_uri
        self._required_scope = required_scope
        self._cache_ttl_s = cache_ttl_s
        self._min_refresh_interval_s = min_refresh_interval_s
        self._fetch_jwks = jwks_fetcher or _default_fetch_jwks

        self._keys: dict[str, Any] = {}
        self._fetched_at: float | None = None
        self._lock = asyncio.Lock()

    def _cache_is_fresh(self, now: float) -> bool:
        return (
            self._fetched_at is not None
            and (now - self._fetched_at) < self._cache_ttl_s
        )

    async def _get_signing_key(self, kid: str) -> Any:
        now = time.monotonic()
        if self._cache_is_fresh(now) and kid in self._keys:
            return self._keys[kid]

        async with self._lock:
            now = time.monotonic()
            if self._cache_is_fresh(now) and kid in self._keys:
                return self._keys[kid]

            can_force_refresh = (
                self._fetched_at is None
                or not self._cache_is_fresh(now)
                or (now - self._fetched_at) >= self._min_refresh_interval_s
            )
            if can_force_refresh:
                try:
                    jwks = await self._fetch_jwks(self._jwks_uri)
                    self._keys = _parse_jwks_keys(jwks)
                    self._fetched_at = time.monotonic()
                except Exception as exc:
                    logger.exception("Failed to fetch JWKS from %s", self._jwks_uri)
                    raise AuthenticationError(
                        "Unable to verify token signing keys."
                    ) from exc

            key = self._keys.get(kid)
            if key is None:
                raise AuthenticationError("Invalid bearer token.")
            return key

    async def verify(self, token: str) -> UserContext:
        try:
            header = jwt.get_unverified_header(token)
        except jwt.InvalidTokenError as exc:
            raise AuthenticationError("Invalid bearer token.") from exc

        if header.get("alg") != "RS256":
            raise AuthenticationError("Invalid bearer token.")

        kid = header.get("kid")
        if not isinstance(kid, str) or not kid:
            raise AuthenticationError("Invalid bearer token.")

        signing_key = await self._get_signing_key(kid)

        try:
            claims = jwt.decode(
                token,
                key=signing_key,
                algorithms=["RS256"],
                audience=self._audience,
                issuer=self._issuer,
                options={
                    "require": ["exp", "sub", "iss", "aud"],
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_nbf": True,
                    "verify_iss": True,
                    "verify_aud": True,
                },
                leeway=30,
            )
        except jwt.ExpiredSignatureError as exc:
            raise AuthenticationError("Token has expired.") from exc
        except jwt.InvalidTokenError as exc:
            raise AuthenticationError("Invalid bearer token.") from exc

        if self._required_scope:
            raw_scp = claims.get("scp", "")
            scopes = raw_scp.split() if isinstance(raw_scp, str) else []
            if self._required_scope not in scopes:
                raise AuthorizationError("Token does not grant the required API scope.")

        role = resolve_role(claims.get("roles"))
        raw_roles = [r for r in claims.get("roles", []) if isinstance(r, str)]

        # In Entra ID, 'oid' is stable across apps in the tenant; fall back to 'sub'.
        subject = str(claims.get("oid") or claims["sub"])
        name = str(claims.get("name") or claims.get("preferred_username") or subject)

        return UserContext(
            subject=subject,
            name=name,
            role=role,
            roles=raw_roles,
            auth_mode="entra",
        )


@lru_cache(maxsize=8)
def _cached_verifier(
    issuer: str,
    audience: str,
    jwks_uri: str,
    required_scope: str | None,
) -> JwksTokenVerifier:
    return JwksTokenVerifier(
        issuer=issuer,
        audience=audience,
        jwks_uri=jwks_uri,
        required_scope=required_scope,
    )


def get_token_verifier(
    settings: Annotated[Settings, Depends(get_settings)],
) -> TokenVerifier:
    required_scope = (
        settings.effective_entra_api_scope.rsplit("/", 1)[-1]
        if settings.effective_entra_api_scope
        else None
    )
    return _cached_verifier(
        issuer=settings.effective_entra_issuer,
        audience=settings.effective_entra_audience,
        jwks_uri=settings.effective_entra_jwks_uri,
        required_scope=required_scope,
    )


async def get_current_user(
    settings: Annotated[Settings, Depends(get_settings)],
    verifier: Annotated[TokenVerifier, Depends(get_token_verifier)],
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)
    ] = None,
    demo_role: Annotated[str | None, Header(alias="X-Demo-Role")] = None,
) -> UserContext:
    if settings.auth_mode == "demo":
        role = demo_role or "mitarbeiter"
        if role not in ("mitarbeiter", "projektleitung"):
            raise HTTPException(
                status_code=422,
                detail=(
                    "Invalid X-Demo-Role. Expected 'mitarbeiter' or 'projektleitung'."
                ),
            )
        return UserContext(
            subject=f"demo:{role}",
            name=f"Demo ({role.capitalize()})",
            role=role,
            roles=[role],
            auth_mode="demo",
        )

    # Entra ID mode: X-Demo-Role is intentionally ignored.
    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not credentials.credentials
    ):
        raise HTTPException(
            status_code=401,
            detail="Missing bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        return await verifier.verify(credentials.credentials)
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=401,
            detail=exc.detail,
            headers={"WWW-Authenticate:", "Bearer"},
        ) from exc
    except AuthorizationError as exc:
        raise HTTPException(status_code=403, detail=exc.detail) from exc
