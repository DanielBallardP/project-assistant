import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient

from project_assistant.auth import AuthorizationError, JwksTokenVerifier
from scripts.mock_oidc import create_mock_oidc_app

ISSUER = "http://127.0.0.1:8001"
AUDIENCE = "project-assistant-dev"


def make_verifier_for_mock_oidc(client: TestClient) -> JwksTokenVerifier:
    async def fetch_from_test_client(uri: str) -> dict[str, Any]:
        assert uri == f"{ISSUER}/.well-known/jwks.json"
        response = client.get("/.well-known/jwks.json")
        response.raise_for_status()
        return response.json()

    return JwksTokenVerifier(
        issuer=ISSUER,
        audience=AUDIENCE,
        jwks_uri=f"{ISSUER}/.well-known/jwks.json",
        jwks_fetcher=fetch_from_test_client,
    )


def test_mock_oidc_tokens_verify_end_to_end_with_jwks_verifier():
    oidc_client = TestClient(create_mock_oidc_app(issuer=ISSUER, audience=AUDIENCE))
    verifier = make_verifier_for_mock_oidc(oidc_client)

    # Mitarbeiter persona
    res_m = oidc_client.post("/token", json={"persona": "mitarbeiter"})
    assert res_m.status_code == 200
    user_m = asyncio.run(verifier.verify(res_m.json()["access_token"]))
    assert user_m.role == "mitarbeiter"
    assert user_m.name == "Peter Gruber (Mock OIDC)"

    # Projektleitung persona
    res_p = oidc_client.post("/token", json={"persona": "projektleitung"})
    assert res_p.status_code == 200
    user_p = asyncio.run(verifier.verify(res_p.json()["access_token"]))
    assert user_p.role == "projektleitung"
    assert user_p.name == "Sabine Wimmer (Mock OIDC)"


def test_mock_oidc_unassigned_persona_fails_closed_with_403():
    oidc_client = TestClient(create_mock_oidc_app(issuer=ISSUER, audience=AUDIENCE))
    verifier = make_verifier_for_mock_oidc(oidc_client)

    res = oidc_client.post("/token", json={"persona": "unassigned"})
    assert res.status_code == 200

    with pytest.raises(AuthorizationError) as exc_info:
        asyncio.run(verifier.verify(res.json()["access_token"]))
    assert exc_info.value.status_code == 403
