"""
Test isolation: every pytest session gets its own throwaway database, model registry and MLflow
store in a temporary folder, so tests need no seeding and never touch local_store/ (development data).
Redis-backed code uses a separate logical database (15 by default; override with TEST_REDIS_URL),
which is cleared at the start and end of the session so velocity counters cannot leak between runs.

This file is imported by pytest before any test module, so the environment variables below are set
before fraudshield_core.config, fraudshield_core.db or fraud_api.main are first imported. config.py calls
load_dotenv() without override, so these values win over .env.
"""

import atexit
import os
import shutil
import tempfile
from pathlib import Path

import pytest

_TEST_ROOT = Path(tempfile.mkdtemp(prefix="fraudshield-tests-"))

os.environ["DB_URL"] = f"sqlite:///{(_TEST_ROOT / 'test.db').as_posix()}"
os.environ["MODEL_REGISTRY_PATH"] = str(_TEST_ROOT / "model_registry")
(_TEST_ROOT / "model_registry").mkdir()
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(_TEST_ROOT / 'mlflow.db').as_posix()}"
os.environ["REDIS_URL"] = os.environ.get("TEST_REDIS_URL", "redis://localhost:6379/15")
# Tests use short tokens (test_token_123), which the API refuses outside development.
os.environ["APP_ENV"] = "development"

from fraudshield_core import config as _config  # noqa: E402
from fraudshield_core import db as _db  # noqa: E402

assert _config.config.DB_URL == os.environ["DB_URL"], "config was imported before tests/conftest.py"
_db.metadata.create_all(_db.engine)


def _flush_test_redis() -> None:
    """Clear the test Redis database, if a Redis server is reachable (Redis tests skip otherwise)."""
    try:
        import redis
        r = redis.from_url(os.environ["REDIS_URL"], socket_connect_timeout=1)
        r.flushdb()
    except Exception:
        pass


_flush_test_redis()


@pytest.fixture(autouse=True)
def _reset_rate_limits():
    """Clear the API's per-token rate-limit counters before each test.

    The suite sends far more than 60 score requests a minute with one token, so on a fast machine a
    later test could get 429 instead of the status it checks. The API's real limits are unchanged;
    only the in-memory counters are cleared between tests.
    """
    from fraud_api import main
    main.limiter.reset()
    yield


def pytest_sessionfinish(session, exitstatus):
    _flush_test_redis()
    _db.engine.dispose()


# Removed at interpreter exit rather than at session finish: the API's model-poll daemon thread
# (fraud_api.main._poll_for_model_update) may still look at the registry folder until then.
atexit.register(shutil.rmtree, _TEST_ROOT, ignore_errors=True)
