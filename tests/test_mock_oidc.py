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


from project_assistant.config import get_settings
from project_assistant.main import create_app


def test_embedded_mock_oidc_works_end_to_end_on_single_app(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("PA_AUTH_MODE", "entra")
    monkeypatch.setenv("PA_ENABLE_MOCK_OIDC", "true")
    get_settings.cache_clear()

    client = TestClient(create_app())

    cfg = client.get("/auth/config")
    assert cfg.status_code == 200
    assert cfg.json()["dev_token_url"] == "/mock-oidc/token"

    # Mint real RS256 token from mounted /mock-oidc and verify against /me
    tok_res = client.post("/mock-oidc/token", json={"persona": "projektleitung"})
    assert tok_res.status_code == 200
    token = tok_res.json()["access_token"]

    me_res = client.get("/me", headers={"Authorization": f"Bearer {token}"})
    assert me_res.status_code == 200
    assert me_res.json()["role"] == "projektleitung"

    # Unassigned persona still fails closed with 403
    tok_403 = client.post("/mock-oidc/token", json={"persona": "unassigned"}).json()[
        "access_token"
    ]
    assert (
        client.get("/me", headers={"Authorization": f"Bearer {tok_403}"}).status_code
        == 403
    )


def test_mock_oidc_route_is_not_mounted_by_default():
    client = TestClient(create_app())
    assert client.get("/mock-oidc/.well-known/jwks.json").status_code == 404
    assert (
        client.post("/mock-oidc/token", json={"persona": "mitarbeiter"}).status_code
        == 405
    )
