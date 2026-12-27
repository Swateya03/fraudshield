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
from schemathesis.checks import (
    content_type_conformance,
    negative_data_rejection,
    not_a_server_error,
    positive_data_acceptance,
    response_headers_conformance,
    response_schema_conformance,
    status_code_conformance,
)

# schemathesis 4 reads FastAPI's OpenAPI 3.1 schema natively (3.x needed an experimental switch).
from fraud_api.main import app
from fraudshield_core import config as _config

# The API expects `Authorization: Bearer <API_TOKEN>` (see verify_token in main.py).
_TOKEN = os.getenv("API_TOKEN", _config.config.API_TOKEN if hasattr(_config, "config") else "")
_AUTH = {"Authorization": f"Bearer {_TOKEN}"}

# Load schema from the ASGI app directly — no network required.
schema = schemathesis.openapi.from_asgi("/openapi.json", app)


# The five checks schemathesis 3.x ran by default, plus schemathesis 4's two stricter ones:
# positive_data_acceptance (a schema-valid request must not be rejected) and negative_data_rejection
# (a schema-violating request must be rejected). They pass now that the schema states what the
# handlers accept and repeated transaction_ids / labels have defined behaviour.
CHECKS = [
    not_a_server_error,
    status_code_conformance,
    content_type_conformance,
    response_headers_conformance,
    response_schema_conformance,
    positive_data_acceptance,
    negative_data_rejection,
]


@schema.parametrize()
def test_api_contract(case):
    """
    schemathesis generates valid inputs for every (endpoint, method, status) triple
    declared in the OpenAPI schema and asserts the response conforms.
    """
    response = case.call(headers=_AUTH)
    if case.path == "/health/ready":
        # Readiness probes return 503 by design when Redis/DB/model are down
        # (no Redis in this job), so skip only the "no 5xx" check here.
        case.validate_response(response, checks=CHECKS, excluded_checks=[not_a_server_error])
    else:
        case.validate_response(response, checks=CHECKS)


# A stateful (link-following) variant was removed: the API declares no OpenAPI
# response links, so it generated nothing beyond test_api_contract, and
# schemathesis 3.28's from_asgi() did not accept a `stateful=` argument.
