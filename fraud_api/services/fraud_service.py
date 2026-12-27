"""
fraud_api/services/fraud_service.py
─────────────────────────────────────
FraudService — the main orchestrator.

Wires together:
  Repository  → fetch user, save score
  FeatureBuilder → build feature vector
  FraudScorer → run strategy
  EventPublisher → notify observers

This is the class from your LLD class diagram (slide 72).
The sequence diagram (slide 73) maps directly to process().
"""

import uuid
import time
from datetime import datetime
from typing import Optional

from fraudshield_core.models import (
    Transaction, FraudScore, FraudEvent,
    Decision, User, Merchant, Device
)
from fraudshield_core.logging import get_logger
from fraud_api.repository.base import (
    UserRepository, TransactionRepository,
    FraudScoreRepository, FraudLabelRepository,
    MerchantRepository, ScoringClaimRepository,
)
from fraud_api.repository.inmemory_repo import InMemoryScoringClaimRepository
from fraud_api.scoring.scorer import FraudScorer
from fraud_api.scoring.feature_builder import FeatureBuilder
from fraud_api.events.publisher import EventPublisher

log = get_logger(__name__)

# Fields that must match for a repeated transaction_id to count as the same transaction.
DUPLICATE_FIELDS = ("user_id", "merchant_id", "device_id", "amount", "currency", "channel", "ip_address")


class TransactionConflict(Exception):
    """transaction_id already recorded with different details."""


class TransactionPending(Exception):
    """transaction_id already recorded, but no stored decision appeared in time."""


def _same_details(a: Transaction, b: Transaction) -> bool:
    def norm(t, f):
        v = getattr(t, f)
        return v.value if hasattr(v, "value") else v
    return all(norm(a, f) == norm(b, f) for f in DUPLICATE_FIELDS)


class FraudService:
    """
    Main orchestrator. Implements the happy path from sequence diagram:

    1. Fetch user        (Repository)
    2. Build features    (FeatureBuilder → Redis + DB)
    3. Score             (FraudScorer → Strategy)
    4. Save score        (Repository)
    5. Publish event     (EventPublisher → Observers)
    6. Return result

    Short-circuits:
      - User blocked → score=1.0 immediately, skip ML
      - Feature build fails → use zero-vector (safe default)
      - Scoring fails → circuit breaker → RuleBasedStrategy
    """

    def __init__(self,
                 user_repo:    UserRepository,
                 txn_repo:     TransactionRepository,
                 score_repo:   FraudScoreRepository,
                 scorer:       FraudScorer,
                 feature_builder: FeatureBuilder,
                 publisher:    EventPublisher,
                 merchant_repo: MerchantRepository = None,
                 claim_repo:   ScoringClaimRepository = None,
                 claim_timeout_s: float = 30.0):
        self.user_repo        = user_repo
        self.txn_repo         = txn_repo
        self.score_repo       = score_repo
        self.scorer           = scorer
        self.feature_builder  = feature_builder
        self.publisher        = publisher
        self.merchant_repo    = merchant_repo
        self.claim_repo       = claim_repo or InMemoryScoringClaimRepository()
        # A claim older than this is treated as abandoned (process died mid-scoring) and may be taken over.
        self.claim_timeout_s  = claim_timeout_s

    def process(self, txn: Transaction,
                merchant:           Optional[Merchant] = None,
                device:             Optional[Device]   = None,
                dry_run:            bool               = False,
                serving_version:    str                = "unknown",
                challenger_version: str                = "",
                wait_s:             float              = 3.0) -> FraudScore:
        """
        Score a transaction end-to-end.
        Returns FraudScore with decision and explanation.

        Repeated transaction_id:
          - different details               -> TransactionConflict
          - a decision is stored            -> that decision (replayed=True); nothing written
          - no decision stored              -> scored now, if this request can claim it
        Claims: one request scores a transaction at a time. A failure releases the claim, so a retry
        scores at once; a claim left by a dead process is taken over after claim_timeout_s. A request
        that cannot claim waits up to wait_s for the decision, then raises TransactionPending.
        Velocity is counted once per transaction, after its decision is saved.
        """
        start_ms = time.time() * 1000

        if dry_run:
            return self._compute(txn, merchant, device, serving_version, challenger_version, start_ms)

        if not self.txn_repo.save(txn):
            existing = self.txn_repo.get_by_id(txn.id)
            if existing is None or not _same_details(existing, txn):
                log.info("duplicate_transaction_conflict", txn_id=txn.id)
                raise TransactionConflict(txn.id)
            stored = self.score_repo.get_by_transaction_id(txn.id)
            if stored is not None:
                return self._replay(stored)

        owner = str(uuid.uuid4())
        stored = self._claim_or_wait(txn.id, owner, wait_s)
        if stored is not None:
            return stored

        try:
            fraud_score = self._compute(txn, merchant, device, serving_version, challenger_version, start_ms)
            saved = self.score_repo.save(fraud_score)
        except Exception:
            self.claim_repo.release(txn.id, owner)      # let a retry score it straight away
            raise

        if not saved:
            # Another request saved a decision first (e.g. it outlived a takeover); use that one.
            self.claim_repo.release(txn.id, owner)
            return self._replay(self.score_repo.get_by_transaction_id(txn.id))

        if fraud_score.strategy_used != "blocked_user_shortcircuit":
            self.feature_builder.count_once(txn.user_id, txn.id)
        self.claim_repo.release(txn.id, owner)
        self._publish(txn, fraud_score)
        return fraud_score

    def _claim_or_wait(self, txn_id: str, owner: str, wait_s: float, poll_s: float = 0.05):
        """None once this owner holds the claim; the stored decision if one appears; or TransactionPending."""
        deadline = time.time() + wait_s
        while True:
            if self.claim_repo.acquire(txn_id, owner, self.claim_timeout_s):
                stored = self.score_repo.get_by_transaction_id(txn_id)
                if stored is None:
                    return None
                self.claim_repo.release(txn_id, owner)
                return self._replay(stored)
            stored = self.score_repo.get_by_transaction_id(txn_id)
            if stored is not None:
                return self._replay(stored)
            if time.time() >= deadline:
                log.warning("transaction_pending", txn_id=txn_id)
                raise TransactionPending(txn_id)
            time.sleep(poll_s)

    @staticmethod
    def _replay(stored: FraudScore) -> FraudScore:
        stored.replayed = True
        log.info("duplicate_transaction_replayed", txn_id=stored.transaction_id)
        return stored

    def _compute(self, txn, merchant, device, serving_version, challenger_version, start_ms) -> FraudScore:
        """Steps 2-6: features and score. Writes nothing to the database."""
        # ── Step 2: Fetch user ──────────────────────────────────
        user = self.user_repo.get_by_id(txn.user_id)
        if user is None:
            user = self._unknown_user(txn.user_id)

        # ── Step 3: Short-circuit if blocked ────────────────────
        # Slide 73 Seq 2: blocked user path
        if user.is_blocked():
            return self._blocked_result(txn, start_ms)

        # ── Step 3b: Look up merchant ─────────────────────────────
        if merchant is None and self.merchant_repo:
            merchant = self.merchant_repo.get_by_id(txn.merchant_id)

        # ── Step 4: Build feature vector ────────────────────────
        features = self.feature_builder.build(txn, user, merchant, device)

        # ── Step 5: Score ────────────────────────────────────────
        # Circuit breaker: if XGBoost fails, scorer auto-switches to fallback
        try:
            result = self.scorer.score(features)
        except Exception as ex:
            log.error("scoring_error", error=str(ex), user_id=txn.user_id,
                      txn_id=txn.id, action="fallback_to_rule_based")
            from fraud_api.scoring.strategies.rule_based import RuleBasedStrategy
            self.scorer.set_strategy(RuleBasedStrategy())
            result = self.scorer.score(features)

        # ── Step 6: Build FraudScore object ─────────────────────
        latency_ms = int(time.time() * 1000 - start_ms)

        log.info("scored",
                 txn_id=txn.id,
                 user_id=txn.user_id,
                 merchant_id=txn.merchant_id,
                 amount=txn.amount,
                 currency=txn.currency,
                 score=round(result["score"], 4),
                 decision=str(result["decision"].value if hasattr(result["decision"], "value") else result["decision"]),
                 strategy=result.get("strategy_used", "unknown"),
                 ab_variant=result.get("ab_variant", "champion"),
                 latency_ms=latency_ms)

        ab_variant = result.get("ab_variant", "champion")
        used_version = (
            challenger_version if ab_variant == "challenger" and challenger_version
            else serving_version
        )
        fraud_score = FraudScore(
            id             = str(uuid.uuid4()),
            transaction_id = txn.id,
            score          = result["score"],
            decision       = result["decision"],
            reason_codes   = result["reason_codes"],
            model_version  = used_version,
            strategy_used  = result["strategy_used"],
            latency_ms     = latency_ms,
            scored_at      = datetime.utcnow(),
            ab_variant     = ab_variant,
        )

        return fraud_score

    def _publish(self, txn: Transaction, fraud_score: FraudScore) -> None:
        event = FraudEvent(
            transaction_id = txn.id,
            user_id        = txn.user_id,
            merchant_id    = txn.merchant_id,
            amount         = txn.amount,
            score          = fraud_score.score,
            decision       = fraud_score.decision,
            reason_codes   = fraud_score.reason_codes,
            model_version  = fraud_score.model_version,
            latency_ms     = fraud_score.latency_ms,
            scored_at      = fraud_score.scored_at,
        )
        try:
            self.publisher.publish(event)
        except Exception as ex:
            log.warning("event_publish_failed", txn_id=txn.id, error=str(ex))

    def _unknown_user(self, user_id: str) -> User:
        """Fallback user when user_id not in database."""
        from fraudshield_core.models import RiskTier, KYCStatus
        return User(
            id=user_id, email="unknown", phone=None,
            risk_tier=RiskTier.UNKNOWN, kyc_status=KYCStatus.PENDING,
            created_at=datetime.utcnow(), updated_at=datetime.utcnow()
        )

    def _blocked_result(self, txn: Transaction, start_ms: float) -> FraudScore:
        """Short-circuit for explicitly blocked users. Saving and publishing happen in process()."""
        latency_ms  = int(time.time() * 1000 - start_ms)
        return FraudScore(
            id             = str(uuid.uuid4()),
            transaction_id = txn.id,
            score          = 1.0,
            decision       = Decision.BLOCK,
            reason_codes   = [{"code": "user_explicitly_blocked", "contribution": 1.0}],
            model_version  = "rule",
            strategy_used  = "blocked_user_shortcircuit",
            latency_ms     = latency_ms,
            scored_at      = datetime.utcnow(),
        )
