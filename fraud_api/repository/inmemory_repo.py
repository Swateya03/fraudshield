"""
fraud_api/repository/inmemory_repo.py
──────────────────────────────────────
In-memory implementation — for unit tests only.
Zero database, zero setup, instant.

Usage in tests:
    repo = InMemoryUserRepository(seed=[user1, user2])
    service = FraudAPI(user_repo=repo, ...)
    # test without any DB
"""

import threading
from typing import Optional, List, Dict
from datetime import datetime
from fraudshield_core.models import (
    User, Transaction, FraudScore, FraudLabel, RiskTier
)
from fraud_api.repository.base import (
    UserRepository, TransactionRepository,
    FraudScoreRepository, FraudLabelRepository, ScoringClaimRepository,
)


class InMemoryUserRepository(UserRepository):

    def __init__(self, seed: List[User] = None):
        self._users: Dict[str, User] = {u.id: u for u in (seed or [])}
        self._history: List[dict] = []

    def get_by_id(self, user_id: str) -> Optional[User]:
        return self._users.get(user_id)

    def get_by_email(self, email: str) -> Optional[User]:
        return next((u for u in self._users.values() if u.email == email), None)

    def save(self, user: User) -> None:
        self._users[user.id] = user

    def update_risk_tier(self, user_id: str, risk_tier: str,
                          changed_by: str = "system", reason: str = None) -> None:
        if user_id in self._users:
            u = self._users[user_id]
            self._users[user_id] = User(
                id=u.id, email=u.email, phone=u.phone,
                risk_tier=RiskTier(risk_tier),
                kyc_status=u.kyc_status,
                created_at=u.created_at,
                updated_at=datetime.utcnow()
            )

    def get_risk_tier_at(self, user_id: str,
                          at_time: datetime) -> Optional[str]:
        # In-memory version: just return current (good enough for tests)
        user = self._users.get(user_id)
        return user.risk_tier.value if user else None


class InMemoryTransactionRepository(TransactionRepository):

    def __init__(self):
        self._txns: Dict[str, Transaction] = {}
        self._lock = threading.Lock()

    def save(self, transaction: Transaction) -> bool:
        with self._lock:
            if transaction.id in self._txns:
                return False
            self._txns[transaction.id] = transaction
            return True

    def get_by_id(self, transaction_id: str) -> Optional[Transaction]:
        return self._txns.get(transaction_id)

    def get_recent_by_user(self, user_id: str, limit: int = 20):
        txns = [t for t in self._txns.values() if t.user_id == user_id]
        return sorted(txns, key=lambda t: t.created_at, reverse=True)[:limit]

    def get_velocity(self, user_id: str, window_hours: int) -> int:
        from datetime import timedelta
        cutoff = datetime.utcnow() - timedelta(hours=window_hours)
        return sum(
            1 for t in self._txns.values()
            if t.user_id == user_id and t.created_at >= cutoff
        )


class InMemoryFraudScoreRepository(FraudScoreRepository):

    def __init__(self):
        self._scores: Dict[str, FraudScore] = {}

    def save(self, score: FraudScore) -> bool:
        if score.transaction_id in self._scores:
            return False
        self._scores[score.transaction_id] = score
        return True

    def get_by_transaction_id(self, tid: str) -> Optional[FraudScore]:
        return self._scores.get(tid)


class InMemoryScoringClaimRepository(ScoringClaimRepository):

    def __init__(self):
        self._claims: Dict[str, tuple] = {}
        self._lock = threading.Lock()

    def acquire(self, transaction_id: str, owner: str, stale_after_s: float) -> bool:
        from datetime import timedelta
        now = datetime.utcnow()
        with self._lock:
            held = self._claims.get(transaction_id)
            if held is None or held[1] < now - timedelta(seconds=stale_after_s):
                self._claims[transaction_id] = (owner, now)
                return True
            return False

    def release(self, transaction_id: str, owner: str) -> None:
        with self._lock:
            if self._claims.get(transaction_id, (None,))[0] == owner:
                del self._claims[transaction_id]


class InMemoryFraudLabelRepository(FraudLabelRepository):

    def __init__(self):
        self._labels: Dict[str, FraudLabel] = {}
        self.history: List[dict] = []
        self._lock = threading.Lock()

    def save(self, label: FraudLabel) -> None:
        self._labels[label.transaction_id] = label

    def upsert(self, label: FraudLabel) -> str:
        with self._lock:
            old = self._labels.get(label.transaction_id)
            if old is None:
                self._labels[label.transaction_id] = label
                return "created"
            if old.is_fraud == label.is_fraud:
                return "unchanged"
            self.history.append({"transaction_id": old.transaction_id, "is_fraud": old.is_fraud,
                                 "label_source": old.label_source, "labeled_by": old.labeled_by,
                                 "labeled_at": old.labeled_at, "notes": old.notes,
                                 "replaced_at": datetime.utcnow()})
            self._labels[label.transaction_id] = label
            return "updated"

    def get_by_transaction_id(self, tid: str) -> Optional[FraudLabel]:
        return self._labels.get(tid)

    def get_unlabeled_reviews(self, limit: int = 50) -> List[dict]:
        return []

    def get_labeled_training_data(self, from_date, to_date) -> List[dict]:
        return []
