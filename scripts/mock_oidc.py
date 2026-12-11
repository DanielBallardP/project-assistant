"""Local development OIDC / JWKS provider for offline Entra-mode testing.

LOCAL DEV ONLY — NEVER USE IN PRODUCTION.

Usage:
    uv run python scripts/mock_oidc.py
    uv run python scripts/mock_oidc.py --port 8001 --audience project-assistant-dev
"""

import argparse

import uvicorn

from project_assistant.mock_oidc import create_mock_oidc_app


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
