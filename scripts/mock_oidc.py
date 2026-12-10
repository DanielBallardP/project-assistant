"""Local development OIDC / JWKS provider for offline Entra-mode testing.

LOCAL DEV ONLY — NEVER USE IN PRODUCTION.

Usage:
    uv run python scripts/mock_oidc.py
    uv run python scripts/mock_oidc.py --port 8001 --audience project-assistant-dev
"""

import argparse
import time
from typing import Any, Literal

import jwt
import uvicorn
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from jwt.algorithms import RSAAlgorithm
from pydantic import BaseModel, Field

PersonaId = Literal["mitarbeiter", "projektleitung", "unassigned"]

PERSONAS: dict[PersonaId, dict[str, Any]] = {
    "mitarbeiter": {
        "oid": "dev-oid-peter",
        "sub": "dev-sub-peter",
        "name": "Peter Gruber (Mock OIDC)",
        "preferred_username": "peter.gruber@anlagenbau.local",
        "roles": ["mitarbeiter"],
    },
    "projektleitung": {
        "oid": "dev-oid-sabine",
        "sub": "dev-sub-sabine",
        "name": "Sabine Wimmer (Mock OIDC)",
        "preferred_username": "sabine.wimmer@anlagenbau.local",
        "roles": ["projektleitung"],
    },
    "unassigned": {
        "oid": "dev-oid-gast",
        "sub": "dev-sub-gast",
        "name": "Ohne Rolle (403-Test)",
        "preferred_username": "gast@anlagenbau.local",
        "roles": [],
    },
}


class TokenRequest(BaseModel):
    persona: PersonaId = "mitarbeiter"
    expires_in: int = Field(default=3600, ge=10, le=86400)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "Bearer"
    expires_in: int
    persona: PersonaId
    name: str
    roles: list[str]


def create_mock_oidc_app(
    *,
    issuer: str = "http://127.0.0.1:8001",
    audience: str = "project-assistant-dev",
    scope: str = "access_as_user",
) -> FastAPI:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    kid = "mock-oidc-key-1"
    public_jwk = RSAAlgorithm.to_jwk(private_key.public_key(), as_dict=True)
    public_jwk["kid"] = kid
    public_jwk["use"] = "sig"

    app = FastAPI(title="Project Assistant Mock OIDC (Local Dev Only)")

    # Allow the local Project Assistant UI (port 8000) to fetch dev tokens in the browser.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8000",
            "http://localhost:8000",
        ],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/.well-known/openid-configuration")
    def openid_configuration() -> dict[str, Any]:
        return {
            "issuer": issuer,
            "jwks_uri": f"{issuer}/.well-known/jwks.json",
            "id_token_signing_alg_values_supported": ["RS256"],
        }

    @app.get("/.well-known/jwks.json")
    def jwks() -> dict[str, Any]:
        return {"keys": [public_jwk]}

    @app.get("/personas")
    def list_personas() -> list[dict[str, Any]]:
        return [
            {
                "id": persona_id,
                "name": info["name"],
                "roles": info["roles"],
            }
            for persona_id, info in PERSONAS.items()
        ]

    @app.post("/token")
    def issue_token(request: TokenRequest) -> TokenResponse:
        persona = PERSONAS[request.persona]
        now = int(time.time())
        claims: dict[str, Any] = {
            "iss": issuer,
            "aud": audience,
            "sub": persona["sub"],
            "oid": persona["oid"],
            "name": persona["name"],
            "preferred_username": persona["preferred_username"],
            "scp": scope,
            "iat": now,
            "nbf": now,
            "exp": now + request.expires_in,
        }
        if persona["roles"]:
            claims["roles"] = list(persona["roles"])

        access_token = jwt.encode(
            claims,
            private_key,
            algorithm="RS256",
            headers={"kid": kid},
        )
        return TokenResponse(
            access_token=access_token,
            expires_in=request.expires_in,
            persona=request.persona,
            name=persona["name"],
            roles=list(persona["roles"]),
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a local-only Mock OIDC / JWKS server for dev testing."
    )
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--audience", default="project-assistant-dev")
    parser.add_argument("--scope", default="access_as_user")
    args = parser.parse_args()

    issuer = f"http://127.0.0.1:{args.port}"
    print(f"LOCAL DEV ONLY — Mock OIDC listening on {issuer}")
    print(f"  JWKS:      {issuer}/.well-known/jwks.json")
    print(f"  Tokens:    POST {issuer}/token")
    print(f"  Audience:  {args.audience}")

    app = create_mock_oidc_app(
        issuer=issuer,
        audience=args.audience,
        scope=args.scope,
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
