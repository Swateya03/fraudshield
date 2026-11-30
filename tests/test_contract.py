"""
tests/test_contract.py
───────────────────────
OpenAPI contract tests using schemathesis.
Runs every declared endpoint against the live schema and validates:
  - HTTP status codes are within the spec-declared set
  - Response bodies match the declared response schema
  - No 5xx errors on valid-schema inputs

Run standalone:
  pytest tests/test_contract.py -v

CI: see .github/workflows/test.yml (contract-tests job).
"""

import os

import pytest
import schemathesis
from schemathesis import experimental

# FastAPI emits OpenAPI 3.1; schemathesis 3.x needs this switch to load it.
experimental.OPEN_API_3_1.enable()

from fraud_api.main import app
from fraudshield_core import config as _config

# The API expects `Authorization: Bearer <API_TOKEN>` (see verify_token in main.py).
_TOKEN = os.getenv("API_TOKEN", _config.config.API_TOKEN if hasattr(_config, "config") else "")
_AUTH = {"Authorization": f"Bearer {_TOKEN}"}

# Load schema from the ASGI app directly — no network required.
schema = schemathesis.from_asgi("/openapi.json", app)


@schema.parametrize()
def test_api_contract(case):
    """
    schemathesis generates valid inputs for every (endpoint, method, status) triple
    declared in the OpenAPI schema and asserts the response conforms.
    """
    response = case.call_asgi(headers=_AUTH)
    if case.path == "/health/ready":
        # Readiness probes return 503 by design when Redis/DB/model are down
        # (no Redis in this job), so skip only the "no 5xx" check here.
        from schemathesis.checks import not_a_server_error
        case.validate_response(response, excluded_checks=(not_a_server_error,))
    else:
        case.validate_response(response)


# A stateful (link-following) variant was removed: the API declares no OpenAPI
# response links, so it generated nothing beyond test_api_contract, and
# schemathesis 3.28's from_asgi() does not accept a `stateful=` argument.
