"""
Scoring claims: retries after a failure, takeover of abandoned claims, velocity counted once, and
batches of stored-but-unscored transactions.

A request claims a transaction before scoring it (scoring_claims table). A failure releases the claim,
so a retry scores at once; a claim left behind by a dead process is taken over once older than
service.claim_timeout_s, by exactly one request. Velocity is counted once per transaction, after its
decision is saved (Redis SET NX marker); without Redis it comes from transaction rows, inserted once.
"""

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from fraud_api import main
from fraudshield_core.db import fraud_scores_table, scoring_claims_table, transactions_table

TOKEN = "test_token_123"
H = {"Authorization": f"Bearer {TOKEN}"}


def _redis_up() -> bool:
    try:
        from fraudshield_core.redis_client import get_redis
        return bool(get_redis().ping())
    except Exception:
        return False


@pytest.fixture(scope="module")
def client():
    mp = pytest.MonkeyPatch()
    mp.setenv("API_TOKEN", TOKEN)
    mp.setenv("APP_ENV", "development")
    yield TestClient(main.app, raise_server_exceptions=False)
    mp.undo()


@pytest.fixture(params=["redis_on", "redis_off"])
def redis_mode(request, monkeypatch):
    fb = main.service.feature_builder
    if request.param == "redis_on":
        if not _redis_up():
            pytest.skip("Redis not available")
        monkeypatch.setattr(fb, "_redis_alive", True)
    else:
        monkeypatch.setattr(fb, "_redis_alive", False)   # FeatureBuilder's own "Redis is down" path
    return request.param


def _txn(**over):
    t = {"transaction_id": f"claim-{uuid.uuid4().hex[:12]}", "user_id": f"cu-{uuid.uuid4().hex[:8]}",
         "merchant_id": "claim_merchant", "amount": 700.0, "currency": "INR", "channel": "pos",
         "ip_address": "10.4.4.4"}
    t.update(over)
    return t


def _rows(table, col, value):
    with main.engine.connect() as c:
        return c.execute(select(func.count()).select_from(table).where(table.c[col] == value)).scalar()


def _store_unscored(t, created_at=None):
    with main.engine.begin() as c:
        c.execute(transactions_table.insert().values(
            id=t["transaction_id"], user_id=t["user_id"], merchant_id=t["merchant_id"], device_id=None,
            amount=t["amount"], currency=t["currency"], channel=t["channel"], ip_address=t["ip_address"],
            created_at=created_at or datetime.utcnow()))


def _redis_velocity(user_id):
    from fraudshield_core.redis_client import get_redis
    v = get_redis().get(f"velocity:{user_id}:1h")
    return int(v) if v else 0


def _capture_features(monkeypatch):
    seen = []
    fb = main.service.feature_builder
    real = fb.build

    def spy(*a, **k):
        fv = real(*a, **k)
        seen.append(fv)
        return fv

    monkeypatch.setattr(fb, "build", spy)
    return seen


def _fail_once(monkeypatch, obj, name):
    real = getattr(obj, name)
    state = {"n": 0}

    def flaky(*a, **k):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("transient failure")
        return real(*a, **k)

    monkeypatch.setattr(obj, name, flaky)


# ── Fail, then retry ───────────────────────────────────────────────────────

class TestRetryAfterFailure:
    def test_feature_build_fails_once_then_retry_scores(self, client, monkeypatch):
        _fail_once(monkeypatch, main.service.feature_builder, "build")
        t = _txn()
        assert client.post("/v1/transactions/score", json=t, headers=H).status_code == 500
        assert _rows(scoring_claims_table, "transaction_id", t["transaction_id"]) == 0   # claim released
        r = client.post("/v1/transactions/score", json=t, headers=H)
        assert r.status_code == 200 and r.headers.get("X-Duplicate-Replay") is None
        assert _rows(fraud_scores_table, "transaction_id", t["transaction_id"]) == 1
        again = client.post("/v1/transactions/score", json=t, headers=H)
        assert again.status_code == 200 and again.headers.get("X-Duplicate-Replay") == "true"

    def test_save_fails_once_then_retry_scores(self, client, monkeypatch):
        _fail_once(monkeypatch, main.service.score_repo, "save")
        t = _txn()
        assert client.post("/v1/transactions/score", json=t, headers=H).status_code == 500
        r = client.post("/v1/transactions/score", json=t, headers=H)
        assert r.status_code == 200
        assert _rows(fraud_scores_table, "transaction_id", t["transaction_id"]) == 1

    def test_batch_item_fails_once_then_retry_scores(self, client, monkeypatch):
        _fail_once(monkeypatch, main.service.feature_builder, "build")
        t = _txn()
        first = client.post("/v1/transactions/score/batch", json={"transactions": [t]}, headers=H).json()
        assert first["results"][0]["error"] == "SCORING_FAILED"
        second = client.post("/v1/transactions/score/batch", json={"transactions": [t]}, headers=H).json()
        assert second["results"][0]["error"] is None and second["results"][0]["decision"]


# ── Velocity counted once ──────────────────────────────────────────────────

class TestVelocityOnce:
    def test_retry_and_repeats_count_once(self, client, monkeypatch, redis_mode):
        """Fail after the features were built, retry, then repeat: the next transaction of the same
        user sees exactly one earlier transaction in its 1h velocity."""
        _fail_once(monkeypatch, main.service.score_repo, "save")
        user = f"vu-{uuid.uuid4().hex[:8]}"
        t1 = _txn(user_id=user)
        assert client.post("/v1/transactions/score", json=t1, headers=H).status_code == 500
        assert client.post("/v1/transactions/score", json=t1, headers=H).status_code == 200
        assert client.post("/v1/transactions/score", json=t1, headers=H).status_code == 200   # replay
        if redis_mode == "redis_on":
            assert _redis_velocity(user) == 1
        assert _rows(transactions_table, "id", t1["transaction_id"]) == 1

        seen = _capture_features(monkeypatch)
        t2 = _txn(user_id=user)
        assert client.post("/v1/transactions/score", json=t2, headers=H).status_code == 200
        v = seen[-1].velocity_1h
        # Redis counters exclude the transaction being scored; the database fallback counts its row too.
        assert v == (1 if redis_mode == "redis_on" else 2)

    def test_takeover_counts_once(self, client, redis_mode):
        user = f"vu-{uuid.uuid4().hex[:8]}"
        t = _txn(user_id=user)
        _store_unscored(t)
        with main.engine.begin() as c:     # a claim left behind by a process that died mid-scoring
            c.execute(scoring_claims_table.insert().values(
                transaction_id=t["transaction_id"], owner="dead-process",
                claimed_at=datetime.utcnow() - timedelta(hours=1)))
        rs = [client.post("/v1/transactions/score", json=t, headers=H) for _ in range(3)]
        assert [r.status_code for r in rs] == [200, 200, 200]
        if redis_mode == "redis_on":
            assert _redis_velocity(user) == 1
        assert _rows(fraud_scores_table, "transaction_id", t["transaction_id"]) == 1

    def test_dry_run_does_not_count(self, client):
        if not _redis_up():
            pytest.skip("Redis not available")
        user = f"vu-{uuid.uuid4().hex[:8]}"
        t = _txn(user_id=user, dry_run=True)
        assert client.post("/v1/transactions/score", json=t, headers=H).status_code == 200
        assert _redis_velocity(user) == 0


# ── Abandoned claims and takeover ──────────────────────────────────────────

class TestTakeover:
    def test_two_simultaneous_requests_take_over_once(self, client):
        t = _txn()
        _store_unscored(t)
        with main.engine.begin() as c:
            c.execute(scoring_claims_table.insert().values(
                transaction_id=t["transaction_id"], owner="dead-process",
                claimed_at=datetime.utcnow() - timedelta(hours=1)))
        calls = {"n": 0}
        lock = threading.Lock()
        real = main.service._compute

        def counting(*a, **k):
            with lock:
                calls["n"] += 1
            time.sleep(0.2)                 # widen the window so both requests overlap
            return real(*a, **k)

        barrier = threading.Barrier(2)

        def go(_):
            barrier.wait()
            return client.post("/v1/transactions/score", json=t, headers=H)

        mp = pytest.MonkeyPatch()
        mp.setattr(main.service, "_compute", counting)
        try:
            with ThreadPoolExecutor(2) as ex:
                rs = list(ex.map(go, range(2)))
        finally:
            mp.undo()
        assert [r.status_code for r in rs] == [200, 200]
        assert calls["n"] == 1                                    # only one request scored
        assert len({r.json()["decision"] for r in rs}) == 1
        assert sorted(r.headers.get("X-Duplicate-Replay") == "true" for r in rs) == [False, True]
        assert _rows(fraud_scores_table, "transaction_id", t["transaction_id"]) == 1
        assert _rows(scoring_claims_table, "transaction_id", t["transaction_id"]) == 0

    def test_fresh_claim_held_by_live_request_is_pending_then_taken_over(self, client, monkeypatch):
        monkeypatch.setattr(main.service, "claim_timeout_s", 30.0)
        t = _txn()
        _store_unscored(t)
        with main.engine.begin() as c:
            c.execute(scoring_claims_table.insert().values(
                transaction_id=t["transaction_id"], owner="live-request", claimed_at=datetime.utcnow()))
        r = client.post("/v1/transactions/score", json=t, headers=H)
        assert r.status_code == 409 and r.json()["detail"]["error"]["code"] == "TRANSACTION_PENDING"
        assert _rows(fraud_scores_table, "transaction_id", t["transaction_id"]) == 0
        with main.engine.begin() as c:     # the live request never finished: its claim goes stale
            c.execute(scoring_claims_table.update()
                      .where(scoring_claims_table.c.transaction_id == t["transaction_id"])
                      .values(claimed_at=datetime.utcnow() - timedelta(seconds=31)))
        r = client.post("/v1/transactions/score", json=t, headers=H)
        assert r.status_code == 200
        assert _rows(fraud_scores_table, "transaction_id", t["transaction_id"]) == 1


# ── Batch of stored but unscored rows ──────────────────────────────────────

class TestBatchUnscored:
    def test_100_stored_unscored_rows_are_scored_quickly(self, client):
        items = [_txn() for _ in range(100)]
        for t in items:
            _store_unscored(t)
        start = time.time()
        r = client.post("/v1/transactions/score/batch", json={"transactions": items}, headers=H)
        elapsed = time.time() - start
        assert r.status_code == 200
        body = r.json()
        assert body["errors"] == 0 and body["count"] == 100
        assert all(x["decision"] and not x["duplicate"] for x in body["results"])
        assert sum(_rows(fraud_scores_table, "transaction_id", t["transaction_id"]) for t in items) == 100
        assert elapsed < 20, f"batch of 100 took {elapsed:.1f}s (a 3 s wait per item would take 300 s)"

    def test_batch_does_not_wait_on_a_live_claim(self, client):
        t = _txn()
        _store_unscored(t)
        with main.engine.begin() as c:
            c.execute(scoring_claims_table.insert().values(
                transaction_id=t["transaction_id"], owner="live-request", claimed_at=datetime.utcnow()))
        start = time.time()
        r = client.post("/v1/transactions/score/batch", json={"transactions": [t]}, headers=H)
        assert time.time() - start < 2
        assert r.json()["results"][0]["error"] == "TRANSACTION_PENDING"
