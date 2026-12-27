"""
API token checks.

Outside development (APP_ENV is anything other than "development", including unset), the API
refuses to start, and refuses requests, when API_TOKEN is empty, is one of the defaults that ship
with this repo, or is shorter than MIN_TOKEN_LENGTH characters. APP_ENV defaults to "production"
so that forgetting to set it fails safe.

The token is read from the environment at call time, so operators can rotate it without a restart
(the request-time check stops a rotation to a weak token from silently taking effect).
"""

import hmac
import os
from typing import Optional

from fraudshield_core.config import config

DEVELOPMENT = "development"
MIN_TOKEN_LENGTH = 32

# Tokens that appear in this repository and so must never protect a real deployment.
KNOWN_DEFAULT_TOKENS = frozenset({
    "dev_token_fraudshield_local_only",   # config.py fallback
    "CHANGE_ME_USE_A_STRONG_SECRET",      # .env.example
    "test_token_123",                     # tests and CI
    "ci_token",                           # retrain/rollback workflows
})


def current_app_env() -> str:
    return (os.getenv("APP_ENV", config.APP_ENV) or "production").strip().lower()


def current_token() -> str:
    return os.getenv("API_TOKEN", config.API_TOKEN) or ""


def token_problem(token: Optional[str] = None, app_env: Optional[str] = None) -> Optional[str]:
    """Return why the configured token is unsafe for this APP_ENV, or None if it is acceptable."""
    env = current_app_env() if app_env is None else app_env.strip().lower()
    if env == DEVELOPMENT:
        return None
    tok = current_token() if token is None else token
    if not tok.strip():
        return f"API_TOKEN is empty (APP_ENV={env})"
    if tok in KNOWN_DEFAULT_TOKENS:
        return f"API_TOKEN is a default value from this repository (APP_ENV={env})"
    if len(tok) < MIN_TOKEN_LENGTH:
        return f"API_TOKEN is shorter than {MIN_TOKEN_LENGTH} characters (APP_ENV={env})"
    return None


def startup_error_message(problem: str) -> str:
    return (
        f"Refusing to start: {problem}. Set API_TOKEN to a random secret of at least "
        f"{MIN_TOKEN_LENGTH} characters (e.g. python -c \"import secrets; print(secrets.token_urlsafe(32))\"), "
        f"or set APP_ENV={DEVELOPMENT} for local development only."
    )


def tokens_match(given: Optional[str], expected: Optional[str]) -> bool:
    """Constant-time comparison. False if either side is missing or empty."""
    if not given or not expected:
        return False
    return hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))
