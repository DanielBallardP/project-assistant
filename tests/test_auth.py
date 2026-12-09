import asyncio
import time
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from pydantic import ValidationError

from project_assistant.auth import (
    AuthenticationError,
    AuthorizationError,
    JwksTokenVerifier,
    resolve_role,
)
from project_assistant.config import Settings

ISSUER = "https://login.microsoftonline.com/test-tenant/v2.0"
AUDIENCE = "test-client-id"
JWKS_URI = "https://login.microsoftonline.com/test-tenant/discovery/v2.0/keys"


def make_rsa_keypair(kid: str) -> tuple[Any, dict[str, Any]]:
    """Generate a real RSA-2048 private key and its public JWK dict."""
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = RSAAlgorithm.to_jwk(private_key.public_key(), as_dict=True)
    jwk["kid"] = kid
    jwk["use"] = "sig"
    return private_key, jwk


@pytest.fixture(scope="module")
def keypair_1() -> tuple[Any, dict[str, Any]]:
    return make_rsa_keypair("key-1")


@pytest.fixture(scope="module")
def keypair_2() -> tuple[Any, dict[str, Any]]:
    return make_rsa_keypair("key-2")


def mint_token(
    private_key: Any,
    *,
    kid: str = "key-1",
    issuer: str = ISSUER,
    audience: str = AUDIENCE,
    roles: Any = ("mitarbeiter",),
    scp: str | None = "access_as_user",
    exp_offset_s: int = 300,
    subject: str = "sub-123",
    oid: str | None = "oid-999",
    name: str | None = "Anna Muster",
) -> str:
    now = int(time.time())
    claims: dict[str, Any] = {
        "iss": issuer,
        "aud": audience,
        "sub": subject,
        "iat": now,
        "nbf": now,
        "exp": now + exp_offset_s,
    }
    if oid is not None:
        claims["oid"] = oid
    if name is not None:
        claims["name"] = name
    if scp is not None:
        claims["scp"] = scp
    if roles is not None:
        claims["roles"] = list(roles) if isinstance(roles, tuple) else roles

    return jwt.encode(
        claims,
        private_key,
        algorithm="RS256",
        headers={"kid": kid},
    )


def make_verifier(
    jwks_keys: list[dict[str, Any]],
    *,
    min_refresh_interval_s: float = 30.0,
) -> tuple[JwksTokenVerifier, dict[str, int]]:
    state = {"fetches": 0}

    async def fake_fetch(uri: str) -> dict[str, Any]:
        assert uri == JWKS_URI
        state["fetches"] += 1
        return {"keys": list(jwks_keys)}

    verifier = JwksTokenVerifier(
        issuer=ISSUER,
        audience=AUDIENCE,
        jwks_uri=JWKS_URI,
        min_refresh_interval_s=min_refresh_interval_s,
        jwks_fetcher=fake_fetch,
    )
    return verifier, state


# --- Role mapping (fail-closed RBAC) ---


def test_resolve_role_prefers_highest_assigned_clearance():
    assert resolve_role(["mitarbeiter"]) == "mitarbeiter"
    assert resolve_role(["projektleitung"]) == "projektleitung"
    assert resolve_role(["mitarbeiter", "projektleitung"]) == "projektleitung"


@pytest.mark.parametrize(
    "raw_roles",
    [None, [], ["unknown-role"], "projektleitung", 123],
)
def test_resolve_role_fails_closed_without_valid_role(raw_roles):
    with pytest.raises(AuthorizationError) as exc_info:
        resolve_role(raw_roles)
    assert exc_info.value.status_code == 403


# --- Happy paths ---


def test_verify_accepts_valid_mitarbeiter_token(keypair_1):
    private_key, jwk = keypair_1
    verifier, state = make_verifier([jwk])
    token = mint_token(private_key, roles=("mitarbeiter",))

    user = asyncio.run(verifier.verify(token))

    assert user.subject == "oid-999"
    assert user.name == "Anna Muster"
    assert user.role == "mitarbeiter"
    assert user.roles == ["mitarbeiter"]
    assert user.auth_mode == "entra"
    assert state["fetches"] == 1


def test_verify_accepts_dual_role_user_as_projektleitung(keypair_1):
    private_key, jwk = keypair_1
    verifier, _ = make_verifier([jwk])
    token = mint_token(private_key, roles=("mitarbeiter", "projektleitung"))

    user = asyncio.run(verifier.verify(token))

    assert user.role == "projektleitung"
    assert set(user.roles) == {"mitarbeiter", "projektleitung"}


# --- Authorization failures (403) ---


def test_verify_rejects_valid_token_without_roles_as_403(keypair_1):
    private_key, jwk = keypair_1
    verifier, _ = make_verifier([jwk])
    token = mint_token(private_key, roles=None)

    with pytest.raises(AuthorizationError) as exc_info:
        asyncio.run(verifier.verify(token))
    assert exc_info.value.status_code == 403


def test_verify_rejects_token_missing_required_scope_as_403(keypair_1):
    private_key, jwk = keypair_1
    verifier, _ = make_verifier([jwk])
    token = mint_token(private_key, scp="User.Read")

    with pytest.raises(AuthorizationError) as exc_info:
        asyncio.run(verifier.verify(token))
    assert exc_info.value.status_code == 403


# --- Authentication / cryptographic failures (401) ---


def test_verify_rejects_expired_token(keypair_1):
    private_key, jwk = keypair_1
    verifier, _ = make_verifier([jwk])
    token = mint_token(private_key, exp_offset_s=-120)

    with pytest.raises(AuthenticationError, match="expired") as exc_info:
        asyncio.run(verifier.verify(token))
    assert exc_info.value.status_code == 401


def test_verify_rejects_wrong_audience(keypair_1):
    private_key, jwk = keypair_1
    verifier, _ = make_verifier([jwk])
    token = mint_token(private_key, audience="some-other-api")

    with pytest.raises(AuthenticationError) as exc_info:
        asyncio.run(verifier.verify(token))
    assert exc_info.value.status_code == 401


def test_verify_rejects_wrong_issuer_from_other_tenant(keypair_1):
    private_key, jwk = keypair_1
    verifier, _ = make_verifier([jwk])
    token = mint_token(
        private_key,
        issuer="https://login.microsoftonline.com/attacker-tenant/v2.0",
    )

    with pytest.raises(AuthenticationError) as exc_info:
        asyncio.run(verifier.verify(token))
    assert exc_info.value.status_code == 401


def test_verify_rejects_signature_from_untrusted_key(keypair_1, keypair_2):
    _, trusted_jwk = keypair_1
    untrusted_private_key, _ = keypair_2
    verifier, _ = make_verifier([trusted_jwk])
    # Attacker claims kid="key-1" but signs with a different private key.
    token = mint_token(untrusted_private_key, kid="key-1")

    with pytest.raises(AuthenticationError) as exc_info:
        asyncio.run(verifier.verify(token))
    assert exc_info.value.status_code == 401


def test_verify_rejects_alg_none_token(keypair_1):
    _, jwk = keypair_1
    verifier, _ = make_verifier([jwk])
    now = int(time.time())
    forged = jwt.encode(
        {
            "iss": ISSUER,
            "aud": AUDIENCE,
            "sub": "attacker",
            "exp": now + 300,
            "roles": ["projektleitung"],
            "scp": "access_as_user",
        },
        key=None,
        algorithm="none",
        headers={"kid": "key-1"},
    )

    with pytest.raises(AuthenticationError) as exc_info:
        asyncio.run(verifier.verify(forged))
    assert exc_info.value.status_code == 401


def test_verify_rejects_malformed_token(keypair_1):
    _, jwk = keypair_1
    verifier, _ = make_verifier([jwk])

    with pytest.raises(AuthenticationError):
        asyncio.run(verifier.verify("not-a-jwt"))


# --- JWKS caching, key rotation & DoS cooldown ---


def test_jwks_keys_are_cached_across_requests(keypair_1):
    private_key, jwk = keypair_1
    verifier, state = make_verifier([jwk])
    token = mint_token(private_key)

    asyncio.run(verifier.verify(token))
    asyncio.run(verifier.verify(token))

    assert state["fetches"] == 1


def test_jwks_refreshes_on_key_rotation(keypair_1, keypair_2):
    private_1, jwk_1 = keypair_1
    private_2, jwk_2 = keypair_2
    published_keys = [jwk_1]
    verifier, state = make_verifier(published_keys, min_refresh_interval_s=0.0)

    # First token uses key-1.
    user_1 = asyncio.run(verifier.verify(mint_token(private_1, kid="key-1")))
    assert user_1.role == "mitarbeiter"
    assert state["fetches"] == 1

    # Entra rotates to key-2.
    published_keys.append(jwk_2)
    user_2 = asyncio.run(
        verifier.verify(mint_token(private_2, kid="key-2", roles=("projektleitung",)))
    )
    assert user_2.role == "projektleitung"
    assert state["fetches"] == 2


def test_unknown_kid_respects_refresh_cooldown(keypair_1):
    private_1, jwk_1 = keypair_1
    verifier, state = make_verifier([jwk_1], min_refresh_interval_s=60.0)

    # Prime the cache with a valid request.
    asyncio.run(verifier.verify(mint_token(private_1, kid="key-1")))
    assert state["fetches"] == 1

    # Repeated requests with bogus kids must NOT trigger repeated JWKS fetches.
    for bogus_kid in ("fake-1", "fake-2", "fake-3"):
        with pytest.raises(AuthenticationError):
            asyncio.run(verifier.verify(mint_token(private_1, kid=bogus_kid)))

    assert state["fetches"] == 1


def test_jwks_fetch_failure_returns_safe_401(keypair_1):
    private_1, _ = keypair_1

    async def broken_fetch(uri: str) -> dict[str, Any]:
        raise RuntimeError("internal upstream DNS detail")

    verifier = JwksTokenVerifier(
        issuer=ISSUER,
        audience=AUDIENCE,
        jwks_uri=JWKS_URI,
        jwks_fetcher=broken_fetch,
    )

    with pytest.raises(AuthenticationError) as exc_info:
        asyncio.run(verifier.verify(mint_token(private_1)))

    assert exc_info.value.status_code == 401
    assert "internal upstream DNS detail" not in exc_info.value.detail


# --- Fail-fast Settings validation ---


def test_entra_settings_require_client_id():
    with pytest.raises(ValidationError, match="PA_ENTRA_CLIENT_ID"):
        Settings(auth_mode="entra", _env_file=None)


def test_entra_settings_require_tenant_id_or_explicit_overrides():
    with pytest.raises(ValidationError, match="PA_ENTRA_TENANT_ID"):
        Settings(auth_mode="entra", entra_client_id="client-1", _env_file=None)


def test_entra_settings_accept_explicit_mock_oidc_overrides():
    settings = Settings(
        auth_mode="entra",
        entra_client_id="dev-client",
        entra_issuer="http://127.0.0.1:8001",
        entra_jwks_uri="http://127.0.0.1:8001/.well-known/jwks.json",
        _env_file=None,
    )
    assert settings.effective_entra_issuer == "http://127.0.0.1:8001"
    assert (
        settings.effective_entra_jwks_uri
        == "http://127.0.0.1:8001/.well-known/jwks.json"
    )
    assert settings.effective_entra_audience == "dev-client"
