"""
API token guard: outside APP_ENV=development the API must not start, or serve requests, with an
empty, default or short API_TOKEN; token comparison is constant-time; and the SSE stream reads the
token the same way as every other endpoint (from the environment at request time).

These tests change APP_ENV and API_TOKEN with monkeypatch, so they are restored after each test
(tests/conftest.py sets APP_ENV=development for the rest of the suite).
"""

import secrets

import pytest
from fastapi.testclient import TestClient

from fraudshield_core import api_token
from fraudshield_core.api_token import (
    KNOWN_DEFAULT_TOKENS, MIN_TOKEN_LENGTH, token_problem, tokens_match,
)
from fraud_api import main

STRONG = secrets.token_urlsafe(32)          # 43 characters
STRONG_2 = secrets.token_urlsafe(32)


def _env(monkeypatch, app_env, token):
    if app_env is None:
        monkeypatch.delenv("APP_ENV", raising=False)
        monkeypatch.setattr(main.config, "APP_ENV", "production")
    else:
        monkeypatch.setenv("APP_ENV", app_env)
    if token is None:
        monkeypatch.delenv("API_TOKEN", raising=False)
    else:
        monkeypatch.setenv("API_TOKEN", token)


# ── The rule itself ────────────────────────────────────────────────────────

class TestTokenProblem:
    @pytest.mark.parametrize("token", sorted(KNOWN_DEFAULT_TOKENS))
    def test_repo_defaults_refused_in_production(self, token):
        assert "default value" in token_problem(token, "production")

    @pytest.mark.parametrize("token", ["", "   "])
    def test_empty_refused_in_production(self, token):
        assert "empty" in token_problem(token, "production")

    def test_short_refused_in_production(self):
        assert "shorter than" in token_problem("x" * (MIN_TOKEN_LENGTH - 1), "production")

    def test_min_length_random_token_accepted(self):
        assert token_problem("x" * MIN_TOKEN_LENGTH, "production") is None
        assert token_problem(STRONG, "production") is None

    @pytest.mark.parametrize("token", ["", "ci_token", "dev_token_fraudshield_local_only"])
    def test_development_allows_anything(self, token):
        assert token_problem(token, "development") is None
        assert token_problem(token, " Development ") is None

    @pytest.mark.parametrize("app_env", ["production", "staging", "dev", "test", "prod", ""])
    def test_every_other_env_is_strict(self, app_env):
        assert token_problem("ci_token", app_env) is not None

    def test_unset_app_env_means_production(self, monkeypatch):
        _env(monkeypatch, None, "ci_token")
        assert api_token.current_app_env() == "production"
        assert token_problem() is not None

    def test_unset_api_token_falls_back_to_config_default_and_is_refused(self, monkeypatch):
        _env(monkeypatch, "production", None)
        monkeypatch.setattr(main.config, "API_TOKEN", "dev_token_fraudshield_local_only")
        assert "default value" in token_problem()


class TestTokensMatch:
    def test_match_and_mismatch(self):
        assert tokens_match(STRONG, STRONG)
        assert not tokens_match(STRONG, STRONG_2)
        assert not tokens_match(STRONG[:-1], STRONG)

    @pytest.mark.parametrize("given,expected", [("", ""), (None, None), ("", "x"), ("x", ""), (None, "x")])
    def test_empty_never_matches(self, given, expected):
        assert not tokens_match(given, expected)

    def test_non_ascii_does_not_raise(self):
        assert not tokens_match("tökén", STRONG)

    def test_uses_hmac_compare_digest(self, monkeypatch):
        calls = []
        real = api_token.hmac.compare_digest

        def spy(a, b):
            calls.append((a, b))
            return real(a, b)

        monkeypatch.setattr(api_token.hmac, "compare_digest", spy)
        assert tokens_match(STRONG, STRONG)
        assert calls == [(STRONG.encode(), STRONG.encode())]


# ── Startup ────────────────────────────────────────────────────────────────

class TestStartup:
    @pytest.mark.parametrize("token", [None, "", "ci_token", "CHANGE_ME_USE_A_STRONG_SECRET", "short-but-not-default"])
    def test_refuses_to_start_outside_development(self, monkeypatch, token):
        _env(monkeypatch, "production", token)
        monkeypatch.setattr(main.config, "API_TOKEN", "dev_token_fraudshield_local_only")
        with pytest.raises(RuntimeError, match="Refusing to start"):
            with TestClient(main.app):
                pass

    def test_refuses_with_app_env_unset(self, monkeypatch):
        _env(monkeypatch, None, None)
        monkeypatch.setattr(main.config, "API_TOKEN", "dev_token_fraudshield_local_only")
        with pytest.raises(RuntimeError, match="Refusing to start"):
            with TestClient(main.app):
                pass

    def test_error_message_does_not_contain_the_token(self, monkeypatch):
        weak = "my-weak-secret-value"
        _env(monkeypatch, "production", weak)
        with pytest.raises(RuntimeError) as err:
            with TestClient(main.app):
                pass
        assert weak not in str(err.value)

    def test_starts_with_strong_token_in_production(self, monkeypatch):
        _env(monkeypatch, "production", STRONG)
        with TestClient(main.app) as c:
            assert c.get("/v1/dashboard/stats", headers={"Authorization": f"Bearer {STRONG}"}).status_code == 200

    def test_starts_with_short_token_in_development(self, monkeypatch):
        _env(monkeypatch, "development", "ci_token")
        with TestClient(main.app) as c:
            assert c.get("/v1/dashboard/stats", headers={"Authorization": "Bearer ci_token"}).status_code == 200


# ── Request time ───────────────────────────────────────────────────────────

class TestRequestTime:
    def test_rotation_to_weak_token_is_refused_with_503(self, monkeypatch):
        c = TestClient(main.app)            # no context manager: startup already covered above
        _env(monkeypatch, "production", STRONG)
        assert c.get("/v1/dashboard/stats", headers={"Authorization": f"Bearer {STRONG}"}).status_code == 200
        monkeypatch.setenv("API_TOKEN", "ci_token")
        r = c.get("/v1/dashboard/stats", headers={"Authorization": "Bearer ci_token"})
        assert r.status_code == 503
        assert r.json()["detail"]["error"]["code"] == "SERVER_MISCONFIGURED"

    def test_rotation_to_new_strong_token_takes_effect(self, monkeypatch):
        c = TestClient(main.app)
        _env(monkeypatch, "production", STRONG)
        monkeypatch.setenv("API_TOKEN", STRONG_2)
        assert c.get("/v1/dashboard/stats", headers={"Authorization": f"Bearer {STRONG}"}).status_code == 401
        assert c.get("/v1/dashboard/stats", headers={"Authorization": f"Bearer {STRONG_2}"}).status_code == 200

    def test_empty_bearer_rejected_even_in_development_with_empty_token(self, monkeypatch):
        c = TestClient(main.app)
        _env(monkeypatch, "development", "")
        assert c.get("/v1/dashboard/stats", headers={"Authorization": "Bearer "}).status_code == 401


# ── Live stream (SSE) ──────────────────────────────────────────────────────

class TestStreamToken:
    """The SSE path used to compare against config.API_TOKEN (read once at import), so a token
    rotated in the environment was ignored there and the old token kept working."""

    def test_permanent_token_reads_environment(self, monkeypatch):
        monkeypatch.setattr(main.config, "API_TOKEN", STRONG)       # value at import time
        _env(monkeypatch, "production", STRONG_2)                   # rotated in the environment
        assert not main._permanent_token_ok(STRONG)
        assert main._permanent_token_ok(STRONG_2)

    def test_permanent_token_refused_when_weak_outside_development(self, monkeypatch):
        _env(monkeypatch, "production", "ci_token")
        assert not main._permanent_token_ok("ci_token")

    def test_stale_config_token_rejected_over_http(self, monkeypatch):
        c = TestClient(main.app)
        monkeypatch.setattr(main.config, "API_TOKEN", STRONG)
        _env(monkeypatch, "production", STRONG_2)
        assert c.get(f"/v1/stream?token={STRONG}").status_code == 401
        assert c.get("/v1/stream").status_code == 401
