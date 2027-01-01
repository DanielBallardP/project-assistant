from fastapi.testclient import TestClient

from project_assistant.config import Settings, get_settings
from project_assistant.llm import get_llm_client
from project_assistant.main import create_app
from project_assistant.rate_limit import SlidingWindowRateLimiter


def test_sliding_window_allows_within_limit_and_blocks_excess():
    now = 100.0
    limiter = SlidingWindowRateLimiter(max_requests=2, window_s=60.0, clock=lambda: now)

    assert limiter.check("1.2.3.4") is None
    now = 110.0
    assert limiter.check("1.2.3.4") is None

    # 3rd request within 60s is blocked with Retry-After based on oldest request (100.0)
    now = 120.0
    retry_after = limiter.check("1.2.3.4")
    assert retry_after == 40

    # Independent IP is unaffected
    assert limiter.check("5.6.7.8") is None

    # Once oldest request ages out (>160.0), the client is allowed again
    now = 161.0
    assert limiter.check("1.2.3.4") is None


def test_api_enforces_rate_limit_per_forwarded_ip(fake_llm):
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        auth_mode="demo",
        enable_raw_chat=True,
        rate_limit_per_minute=2,
    )
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    client = TestClient(app)

    headers_a = {"X-Forwarded-For": "203.0.113.10, 10.0.0.1"}
    headers_b = {"X-Forwarded-For": "203.0.113.20"}

    assert (
        client.post("/chat", json={"message": "1"}, headers=headers_a).status_code
        == 200
    )
    assert (
        client.post("/chat", json={"message": "2"}, headers=headers_a).status_code
        == 200
    )

    blocked = client.post("/chat", json={"message": "3"}, headers=headers_a)
    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) >= 1

    # A different client IP is not affected
    assert (
        client.post("/chat", json={"message": "1"}, headers=headers_b).status_code
        == 200
    )
