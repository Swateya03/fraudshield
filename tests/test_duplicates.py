"""
Repeated transaction_id and repeated labels.

Score: same id and same details -> the stored decision, nothing new written; different details -> 409.
Label: same value -> 200, unchanged; different value -> updated, old value kept in fraud_label_history.
Batch: same rules per item, and never raw exception text. Simultaneous requests are tested with threads.
"""

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from fraud_api import main
from fraudshield_core.db import (
    fraud_label_history_table, fraud_labels_table, fraud_scores_table, transactions_table,
)

TOKEN = "test_token_123"
H = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture(scope="module")
def client():
    mp = pytest.MonkeyPatch()
    mp.setenv("API_TOKEN", TOKEN)
    mp.setenv("APP_ENV", "development")
    yield TestClient(main.app, raise_server_exceptions=False)
    mp.undo()


def _txn(**over):
    t = {"transaction_id": f"dup-{uuid.uuid4().hex[:12]}", "user_id": "dup_user",
         "merchant_id": "dup_merchant", "amount": 1250.0, "currency": "INR", "channel": "upi",
         "ip_address": "10.1.2.3"}
    t.update(over)
    return t


def _count(table, txn_id):
    with main.engine.connect() as c:
        return c.execute(select(func.count()).select_from(table)
                         .where(table.c[("id" if table is transactions_table else "transaction_id")] == txn_id)).scalar()


def _velocity(user_id):
    try:
        from fraudshield_core.redis_client import get_redis
        return get_redis().get(f"velocity:{user_id}:1h")
    except Exception:
        return None


# ── Score ──────────────────────────────────────────────────────────────────

class TestScoreDuplicates:
    def test_same_details_returns_stored_decision_and_writes_nothing(self, client):
        t = _txn(user_id=f"u-{uuid.uuid4().hex[:8]}")
        first = client.post("/v1/transactions/score", json=t, headers=H)
        assert first.status_code == 200
        vel = _velocity(t["user_id"])
        again = client.post("/v1/transactions/score", json=t, headers=H)
        assert again.status_code == 200
        assert again.headers.get("X-Duplicate-Replay") == "true"
        for k in ("transaction_id", "fraud_probability", "decision", "reason_codes", "model_version"):
            assert again.json()[k] == first.json()[k]
        assert _count(transactions_table, t["transaction_id"]) == 1
        assert _count(fraud_scores_table, t["transaction_id"]) == 1
        assert _velocity(t["user_id"]) == vel          # no second Redis increment

    @pytest.mark.parametrize("change", [{"amount": 1251.0}, {"user_id": "someone_else"},
                                        {"channel": "pos"}, {"merchant_id": "m2"},
                                        {"ip_address": "10.9.9.9"}, {"currency": "USD"},
                                        {"device_id": "dev-x"}])
    def test_different_details_409(self, client, change):
        t = _txn()
        assert client.post("/v1/transactions/score", json=t, headers=H).status_code == 200
        r = client.post("/v1/transactions/score", json={**t, **change}, headers=H)
        assert r.status_code == 409
        assert r.json()["detail"]["error"]["code"] == "TRANSACTION_ID_CONFLICT"
        assert _count(fraud_scores_table, t["transaction_id"]) == 1

    def test_dry_run_of_existing_id_writes_nothing(self, client):
        t = _txn()
        client.post("/v1/transactions/score", json=t, headers=H)
        r = client.post("/v1/transactions/score", json={**t, "amount": 9.0, "dry_run": True}, headers=H)
        assert r.status_code == 200
        assert _count(fraud_scores_table, t["transaction_id"]) == 1

    def test_recorded_without_decision_is_scored(self, client):
        """A stored transaction with no decision (e.g. seeded data) is scored, as on main."""
        t = _txn()
        with main.engine.begin() as c:
            c.execute(transactions_table.insert().values(
                id=t["transaction_id"], user_id=t["user_id"], merchant_id=t["merchant_id"],
                device_id=None, amount=t["amount"], currency=t["currency"], channel=t["channel"],
                ip_address=t["ip_address"], created_at=main.datetime.utcnow()))
        r = client.post("/v1/transactions/score", json=t, headers=H)
        assert r.status_code == 200 and r.headers.get("X-Duplicate-Replay") is None
        assert _count(fraud_scores_table, t["transaction_id"]) == 1
        again = client.post("/v1/transactions/score", json=t, headers=H)
        assert again.headers.get("X-Duplicate-Replay") == "true"
        assert again.json()["decision"] == r.json()["decision"]

    def test_simultaneous_same_details(self, client):
        t = _txn(user_id=f"u-{uuid.uuid4().hex[:8]}")
        barrier = threading.Barrier(6)

        def go():
            barrier.wait()
            return client.post("/v1/transactions/score", json=t, headers=H)

        with ThreadPoolExecutor(6) as ex:
            rs = list(ex.map(lambda _: go(), range(6)))
        assert [r.status_code for r in rs] == [200] * 6
        assert len({r.json()["decision"] for r in rs}) == 1
        assert len({r.json()["fraud_probability"] for r in rs}) == 1
        assert sum(r.headers.get("X-Duplicate-Replay") == "true" for r in rs) == 5
        assert _count(fraud_scores_table, t["transaction_id"]) == 1

    def test_simultaneous_different_details(self, client):
        t = _txn()
        bodies = [t, {**t, "amount": 99.0}]
        barrier = threading.Barrier(2)

        def go(b):
            barrier.wait()
            return client.post("/v1/transactions/score", json=b, headers=H)

        with ThreadPoolExecutor(2) as ex:
            rs = list(ex.map(go, bodies))
        assert sorted(r.status_code for r in rs) == [200, 409]
        assert _count(fraud_scores_table, t["transaction_id"]) == 1


# ── Batch ──────────────────────────────────────────────────────────────────

class TestBatchDuplicates:
    def test_rules_apply_per_item(self, client):
        a, b = _txn(), _txn()
        client.post("/v1/transactions/score", json=a, headers=H)
        items = [a, {**a, "amount": 1.0}, b, b]
        r = client.post("/v1/transactions/score/batch", json={"transactions": items}, headers=H)
        assert r.status_code == 200
        res = r.json()["results"]
        assert res[0]["duplicate"] is True and res[0]["error"] is None
        assert res[1]["error"] == "TRANSACTION_ID_CONFLICT"
        assert res[2]["duplicate"] is False and res[2]["decision"]
        assert res[3]["duplicate"] is True and res[3]["decision"] == res[2]["decision"]
        assert r.json()["errors"] == 1
        assert _count(fraud_scores_table, b["transaction_id"]) == 1

    def test_never_returns_exception_text(self, client, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError('(sqlite3.IntegrityError) UNIQUE constraint failed [SQL: INSERT INTO secret]')
        monkeypatch.setattr(main.service, "process", boom)
        r = client.post("/v1/transactions/score/batch", json={"transactions": [_txn()]}, headers=H)
        assert r.status_code == 200
        assert r.json()["results"][0]["error"] == "SCORING_FAILED"
        assert "INSERT" not in r.text and "sqlite" not in r.text.lower()


# ── Labels ─────────────────────────────────────────────────────────────────

class TestLabelDuplicates:
    def _label(self, client, txn_id, value, notes=None):
        return client.post("/v1/labels", json={"transaction_id": txn_id, "is_fraud": value, "notes": notes}, headers=H)

    def _stored(self, txn_id):
        with main.engine.connect() as c:
            row = c.execute(select(fraud_labels_table).where(fraud_labels_table.c.transaction_id == txn_id)).fetchone()
            hist = c.execute(select(fraud_label_history_table)
                             .where(fraud_label_history_table.c.transaction_id == txn_id)
                             .order_by(fraud_label_history_table.c.replaced_at)).fetchall()
        return row, hist

    def test_same_value_again_is_unchanged(self, client):
        tid = f"lab-{uuid.uuid4().hex[:10]}"
        assert self._label(client, tid, True, "first").json()["status"] == "created"
        before, _ = self._stored(tid)
        r = self._label(client, tid, True, "second")
        assert r.status_code == 200 and r.json()["status"] == "unchanged" and r.json()["saved"] is False
        after, hist = self._stored(tid)
        assert tuple(after) == tuple(before) and hist == []

    def test_different_value_updates_and_keeps_history(self, client):
        tid = f"lab-{uuid.uuid4().hex[:10]}"
        self._label(client, tid, True, "chargeback")
        old, _ = self._stored(tid)
        r = self._label(client, tid, False, "customer confirmed")
        assert r.status_code == 200 and r.json()["status"] == "updated"
        new, hist = self._stored(tid)
        assert bool(new.is_fraud) is False and new.notes == "customer confirmed"
        assert len(hist) == 1
        h = hist[0]
        assert bool(h.is_fraud) is True and h.label_source == old.label_source
        assert h.labeled_at == old.labeled_at and h.notes == "chargeback" and h.replaced_at is not None

    def test_simultaneous_labels(self, client):
        tid = f"lab-{uuid.uuid4().hex[:10]}"
        values = [True] * 4 + [False] * 4
        barrier = threading.Barrier(len(values))

        def go(v):
            barrier.wait()
            return self._label(client, tid, v)

        with ThreadPoolExecutor(len(values)) as ex:
            rs = list(ex.map(go, values))
        assert all(r.status_code == 200 for r in rs)
        statuses = [r.json()["status"] for r in rs]
        assert statuses.count("created") == 1
        row, hist = self._stored(tid)
        assert _count(fraud_labels_table, tid) == 1
        # every "updated" left exactly one history row, and history alternates values consistently
        assert len(hist) == statuses.count("updated")
        assert bool(row.is_fraud) == (not bool(hist[-1].is_fraud) if hist else bool(row.is_fraud))
