<p align="center"><img src="assets/banner.svg" width="100%" alt="FraudShield. A metric is only as good as its split. AUC-ROC on held-out test users over 10 generated synthetic datasets: supervised 0.906 to 0.933; PU learning with a train/test leak 0.953; PU learning with the leak fixed 0.898 to 0.930, below supervised on every dataset."></p>

Real-time card-not-present fraud detection, with an automated drift, retrain, promote and rollback loop.

XGBoost + Platt calibration · 21 features · SHAP reason codes · PSI drift detection · auto-rollback · 188 tests · synthetic data

## Summary

Most fraud labels arrive late or never: a transaction that is not confirmed as fraud is not confirmed as legitimate either. FraudShield scores payments in real time with a supervised XGBoost model and includes an opt-in positive-unlabelled (PU) learning path, in the style of Elkan and Noto, that treats unlabelled transactions as confidence-weighted negatives. Every metric below is the median and full range over 10 generated synthetic datasets (seeds 1–10), each run through `seed_data.py` → `train_model.py` → `verify_metrics.py` by `scripts/metric_sweep.py`.

- $`\color{#F5B544}\textit{The PU-learning gain was a leak.}`$ Earlier versions reported PU learning at AUC-ROC 0.94. Both PU models had been fitted on the held-out labelled rows; with that fixed, PU scores a median AUC-ROC of 0.916 (0.898–0.930) against 0.925 (0.906–0.933) for supervised over 10 generated synthetic datasets, lower on all 10, so supervised stays the default.
- $`\color{#F5B544}\textit{Precise blocks, partial recall.}`$ Over 10 generated synthetic datasets, at the BLOCK threshold (0.85), precision is 0.92–0.96 (median 0.94) and the false-positive rate 0.4–1.1%, but recall is 0.45–0.63 (median 0.54).
- $`\color{#F5B544}\textit{The loop catches a bad model.}`$ A genuinely worse model (retrained with its nine strongest features blanked; AUC 0.668 on held-out users), promoted to champion, failed the health check, and the rollback script restored the previous champion.

All results are on synthetic data and are likely optimistic for real transactions.

<details>
<summary>Video introduction (71 s)</summary>

<a href="assets/fraudshield_intro.mp4"><img src="assets/fraudshield_teaser.gif" width="640" alt="Animated introduction: a 3 a.m. crypto purchase is scored at 0.8899 and blocked, then the SHAP reasons are shown"></a>

The video follows one real fraud burst from the synthetic dataset (customer <code>u_ee18177931</code>); every score and reason code on screen comes from a fresh run of this repo. [Full video with sound](assets/fraudshield_intro.mp4).

</details>

## Contents

[Questions](#questions) · [Design decisions](#design-decisions) · [Setup](#setup) · [Quick start](#quick-start) · [PU learning](#pu-learning-elkan-and-noto) · [Results](#results) · [Thresholds](#decision-thresholds) · [Features](#features-21) · [API](#api-reference) · [Dashboard](#dashboard-pages) · [Drift](#psi-drift-detection) · [MLOps loop](#mlops-loop) · [Auto-rollback](#auto-rollback) · [Metrics](#prometheus-metrics) · [Tests](#running-tests) · [Config](#key-configuration-env) · [Production features](#production-features) · [Path to production](#path-to-production) · [Scaling the design](#scaling-the-design-concept) · [Limitations](#known-limitations) · [Licence](#licence)

## Questions

<table>
<tr><th width="40%">Question</th><th>Result</th></tr>
<tr>
<td valign="top">

<b>Q1</b> $`\color{#2DD4BF}\textit{Does PU learning beat supervised training?}`$<br>
On the same held-out test users, with no leakage between train and test.

</td>
<td valign="top">

$`\color{#F5B544}\textit{No, once the leak is removed.}`$<br>
PU learning scores a median AUC-ROC of 0.916 (0.898–0.930) against 0.925 (0.906–0.933) for supervised over 10 generated synthetic datasets, lower on all 10, and its calibrated scores never reach the BLOCK threshold.<br>
<sub>[Results](#results)</sub>

</td>
</tr>
<tr>
<td valign="top">

<b>Q2</b> $`\color{#2DD4BF}\textit{Do the metrics hold across reruns?}`$<br>
Each run regenerates the synthetic data from scratch.

</td>
<td valign="top">

$`\color{#F5B544}\textit{By about 0.01 AUC either way.}`$<br>
Ten generated synthetic datasets give AUC-ROC 0.910–0.933 (median 0.923) and BLOCK precision 0.92–0.96, so the README reports medians and full ranges. A recorded seed and anchor reproduce a run exactly.<br>
<sub>[Known limitations](#known-limitations)</sub>

</td>
</tr>
<tr>
<td valign="top">

<b>Q3</b> $`\color{#2DD4BF}\textit{Does the loop catch a degraded model?}`$<br>
A model that passes promotion by mistake should be rolled back.

</td>
<td valign="top">

$`\color{#F5B544}\textit{Yes, in a local test.}`$<br>
A model retrained with its nine strongest features blanked scored AUC 0.668 and precision 0.35 on held-out users (re-scored on real features: 0.668). It failed both offline floors (0.70 and 0.60), and the rollback script restored the previous champion (exit code 2). The online Prometheus check was skipped: no Prometheus was running.<br>
<sub>[Auto-rollback](#auto-rollback)</sub>

</td>
</tr>
</table>

## Design decisions

| Area | Decision | Rationale |
|---|---|---|
| **Architecture** | Repository + Strategy Pattern | Every infrastructure dependency is behind an interface. The scoring strategy (`RuleBasedStrategy` / `XGBoostStrategy`) is swappable at startup. The API does not know which one it is using, so tests run without a model file, and a new champion can be hot-reloaded without a restart via `POST /v1/model/reload`. |
| **Training** | Supervised by default, PU learning opt-in | Supervised training treats "not confirmed fraud" as legitimate, while a share of real fraud is never labelled (late chargebacks, unreported small amounts). The opt-in PU path assigns confidence-weighted soft labels to unlabelled data. On this synthetic data it does not beat supervised once the evaluation is leak-free (see [Results](#results)), so it stays off by default (`USE_PU_LEARNING`). |
| **Calibration** | Platt Scaling on XGBoost | XGBoost produces well-ranked outputs but poorly calibrated probabilities at extreme thresholds. The model is wrapped in `CalibratedClassifierCV` fitted on a held-out calibration set. The BLOCK threshold (0.85) is meant to read as an 85% probability of fraud, which uncalibrated scores do not support. |
| **Evaluation** | GroupShuffleSplit by user_id | Train/test split is done by `user_id` group, not randomly. Random splitting leaks entity-level features (velocity history, user averages) from train to test, producing optimistic evaluation. GroupShuffleSplit ensures a user's transactions appear only in train or test, never both. |
| **Idempotency** | Redis-Backed Deduplication | `Idempotency-Key` header deduplicates scoring requests in Redis with 24h TTL. Retries are safe: the same key always returns the same cached response. Prevents double-scoring on client retries, which would inflate velocity features. |
| **Testing** | Hypothesis Property-Based Tests | Hypothesis generates 100 random `FeatureVector` instances and asserts scoring invariants: score always in [0,1], decision always consistent with thresholds, no NaN in output. This covers edge cases hand-written tests tend to miss, such as null velocities, extreme z-scores and boundary amounts. |

## Setup

```bash
cp .env.example .env          # APP_ENV=development; set a strong API_TOKEN for anything else

python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .              # required — makes fraud_api / fraudshield_core importable
```

## Quick start

```bash
docker-compose up -d redis

python scripts/seed_data.py   # 90 days of synthetic transactions
python scripts/train_model.py # train XGBoost champion

cd dashboard ; npm install   # install dashboard deps once
honcho start                  # starts API + simulator + dashboard in one terminal
```

`honcho` reads the `Procfile` at the project root and runs all three processes together, colour-coding each line by service. Ctrl-C kills everything cleanly.

To change the simulator's transaction rate, edit `Procfile` and append `--rate 1.0` (1/s) or `--rate 5.0` (1/5s) to the `simulator:` line.

| Service | URL |
|---|---|
| API + interactive docs | http://localhost:8000 / /docs |
| Dashboard | http://localhost:3000 |
| Prometheus metrics | http://localhost:8000/metrics |
| Health | http://localhost:8000/health |

### Full stack (Prometheus, Grafana, Jaeger)

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/).

Run Docker for observability and honcho for the API:

```bash
# Terminal 1: observability stack (background)
docker-compose up -d

# Terminal 2: API, simulator and dashboard
honcho start
```

| Service | URL | Login |
|---|---|---|
| Dashboard | http://localhost:3000 | — |
| Grafana | http://localhost:3001 | admin / fraudshield |
| Prometheus | http://localhost:9090 | — |
| Jaeger (tracing) | http://localhost:16686 | — |

Grafana runs on port 3001 so it does not clash with the dashboard dev server, and shows "No data" until `honcho start` is running, because Prometheus scrapes the live API.

Set `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317` in `.env` to enable distributed tracing to Jaeger.

## PU learning (Elkan and Noto)

Standard supervised learning for fraud requires clean binary labels. In production, most transactions are unlabelled: neither confirmed as fraud nor confirmed as legitimate. Treating all of them as hard negatives biases the model towards missing fraud.

```python
# Step 1: Train initial model on all data (fraud=1, rest=0)
model_init.fit(X, y_partial)

# Step 2: Score unlabeled — assign soft negatives by confidence
probs_unlabeled = model_init.predict_proba(X_unlabeled)[:, 1]
confidence_weights = 1.0 - probs_unlabeled    # low prob = confident negative
soft_labels = (probs_unlabeled >= 0.5).astype(int)

# Step 3: Retrain on combined labeled + weighted unlabeled dataset
model_final.fit(X_combined, y_combined, sample_weight=weights)

# Step 4: Calibrate with Platt scaling on held-out set
calibrated = CalibratedClassifierCV(model_final, cv="prefit", method="sigmoid")
calibrated.fit(X_cal, y_cal)
```

**Intuition.** An unlabelled transaction with a low initial fraud score is probably legitimate, so it gets a high weight as a negative. One with a high score may be undetected fraud, so it gets a low weight and adds less noise to retraining.

## Results

All numbers are on synthetic data, measured on held-out test users that no model saw during fitting, calibration or threshold selection. Each value is the median and the full range over 10 generated synthetic datasets (seeds 1–10, all anchored at 2026-12-27 00:00 UTC), each run through `seed_data.py` → `train_model.py` → `verify_metrics.py` by `scripts/metric_sweep.py`. The same seed and anchor give identical numbers on any day.

```bash
python scripts/metric_sweep.py --seeds 1-10 --anchor-time 2026-12-27T00:00:00   # about 20 min; isolated temp stores
# one dataset by hand:
python scripts/seed_data.py --seed 3 --anchor-time 2026-12-27T00:00:00
python scripts/verify_metrics.py      # retrains both models, writes local_store/verified_metrics.json
```

### Supervised champion (default)

| Metric | Median | Range (10 generated synthetic datasets) | Rollback floor | Status |
|---|---|---|---|---|
| AUC-ROC | **0.923** | 0.910 – 0.933 | ≥ 0.70 | `HEALTHY` |
| AUC-PR | **0.838** | 0.820 – 0.860 | — | |
| Precision @ BLOCK (0.85) | **0.94** | 0.92 – 0.96 | ≥ 0.60 | `HEALTHY` |
| Recall @ BLOCK (0.85) | **0.54** | 0.45 – 0.63 | — | the rest goes to REVIEW or is missed |
| False-positive rate @ BLOCK | **0.7 %** | 0.4 – 1.1 % | — | |
| Precision @ REVIEW (0.50) | **0.85** | 0.81 – 0.86 | — | |
| Recall @ REVIEW (0.50) | **0.77** | 0.75 – 0.80 | — | |

### PU learning vs supervised (same test users)

Median, with the range over 10 generated synthetic datasets in brackets.

| Metric | Supervised | PU learning | |
|---|---|---|---|
| AUC-ROC | **0.925** (0.906 – 0.933) | 0.916 (0.898 – 0.930) | PU lower on all 10 datasets |
| AUC-PR | **0.840** (0.817 – 0.863) | 0.827 (0.802 – 0.854) | PU lower on all 10 datasets |
| Highest score on any test payment | 0.89 (0.87 – 0.90) | 0.49 (0.46 – 0.51) | PU never reaches BLOCK (0.85) |

**What changed.** Earlier versions of this README reported PU at AUC-ROC 0.94 with a 4-point lower false-positive rate. That came from a leak: both PU models were fitted on every row, including the held-out labelled test rows, and then evaluated on those same rows (the leaky code reproduces 0.953). `pu_learning.py` now splits off test and calibration users before any fitting, and `tests/test_training_hygiene.py` fails if a test user reaches training. Other fixes from the same check:
- the training-time threshold is now chosen on the validation set, not the test set;
- training features are computed over each user's full history, as the live API does (they were computed over labelled rows only);
- `ml_pipeline/data/schema.py` is now committed (a `data/` rule in `.gitignore` had hidden it), and `multimethod` is pinned so `pandera` imports.

## Decision thresholds

The decision thresholds are configuration, not learned: BLOCK at 0.85 targets high precision (customer experience) and REVIEW at 0.50 targets fraud capture. Over the 10 generated synthetic datasets BLOCK precision is 0.92–0.96 (meets a ≥ 0.90 target on every one), while REVIEW recall is 0.75–0.80, below a 0.85 target, so a lower REVIEW threshold would be needed to reach it. Separately, training picks the F1-maximising threshold on the validation set and reports it in the model metadata.

**Fraud probability to decision**

```
 0.0 ──────────────── 0.50 ──────────────── 0.85 ──────────── 1.0
 │        ALLOW         │        REVIEW        │      BLOCK       │
                  Review floor           Block floor
```

Both thresholds are set by environment variables (`FRAUD_THRESHOLD`, `REVIEW_THRESHOLD`), so they can be adjusted without code changes as the model is retrained on new labels.

## Features (21)

Velocity features carry the most signal for card-not-present fraud, because account takeover typically produces a burst of transactions in a short window. They are computed from Redis sorted sets at inference time, in under 5 ms per request. Amount features are normalised to INR and expressed relative to the user's own history rather than the population: a ₹1,00,000 transaction is normal for one user and suspicious for another.

The exact 21 features are in `FeatureVector.FEATURE_NAMES` (`fraudshield_core/models.py`). Velocity windows are **1h / 6h / 24h**. Amount behaviour is captured via `amount_ratio` and `amount_zscore` (computed against the user's own expanding history); `user_avg_amount` / `user_std_amount` are intermediate columns, not model inputs.

| Group | Features |
|---|---|
| **Velocity** (Redis-backed, real-time) | `velocity_1h` · `velocity_6h` · `velocity_24h` · `time_since_last_txn_secs` |
| **Amount** (normalised to INR) | `log_amount` · `amount_ratio` · `amount_zscore` · `is_round_amount` |
| **Risk signals** | `merchant_risk_score` · `ip_fraud_history` · `channel_risk` · `merchant_tenure_days` · `geo_mismatch` |
| **Device / user** | `device_trust_score` · `is_new_device` · `is_new_user` · `hours_since_profile_update` |
| **Time** | `hour_of_day` · `day_of_week` · `is_weekend` · `is_late_night` |

## API reference

All endpoints except `/health*` and `/metrics` require `Authorization: Bearer <API_TOKEN>`. Outside `APP_ENV=development` the token must be at least 32 characters and not one of the defaults in this repo, or the API will not start. Generate one with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

Rate limit: **300 req/min per token** (100/sec burst; configurable via `RATE_LIMIT_PER_SECOND`). Response headers `X-RateLimit-*` show remaining budget.

### Scoring

| Method | Endpoint | Notes |
|---|---|---|
| `POST` | `/v1/transactions/score` | Score one transaction; supports `dry_run`, `Idempotency-Key` header |
| `POST` | `/v1/transactions/score/batch` | Up to 100 transactions per call; per-item error isolation; 10 req/min |
| `POST` | `/v1/transactions/score/explain` | Dry-run score + SHAP reason codes inline (never persisted) |

### Transactions

| Method | Endpoint | Notes |
|---|---|---|
| `GET` | `/v1/transactions` | List recent scores; filterable by `user_id`, `decision`, cursor-paginated |
| `GET` | `/v1/transactions/{id}` | Single transaction + score |
| `GET` | `/v1/transactions/{id}/explain` | Stored SHAP reason codes for a past transaction |

### Users

| Method | Endpoint | Notes |
|---|---|---|
| `GET` | `/v1/users/{id}` | User profile |
| `GET` | `/v1/users/{id}/history` | Risk tier change audit trail (SCD Type-2) |
| `PATCH` | `/v1/users/{id}/risk-tier` | Analyst override; change is logged with caller IP |

### Model

| Method | Endpoint | Notes |
|---|---|---|
| `GET` | `/v1/model/info` | Champion metadata |
| `GET` | `/v1/model/versions` | All versions in the local registry |
| `GET` | `/v1/model/features` | Feature names from the current champion |
| `GET` | `/v1/model/card` | Structured card: metrics, features, thresholds |
| `POST` | `/v1/model/reload` | Hot-reload champion from disk without restarting |
| `POST` | `/v1/model/promote/{version}` | Promote a registry version to champion |
| `POST` | `/v1/model/retrain` | Background retrain (202 Accepted); 409 if already running |

### Other

| Method | Endpoint | Notes |
|---|---|---|
| `GET` | `/v1/drift/report` | PSI drift detection (live); auto-queues retrain when `DRIFT_AUTO_RETRAIN=true` |
| `GET` | `/v1/stream` | SSE push per scored transaction; auth via `?token=` |
| `POST` | `/v1/stream/token` | Exchange API token for 60s SSE token (browsers can't set headers on EventSource) |
| `POST` | `/v1/labels` | Submit or change a fraud label (chargeback / human review); changes are kept in `fraud_label_history` |
| `GET` | `/v1/dashboard/stats` | 24-hour scoring summary |
| `GET` | `/health` | Deep check — DB + Redis + model; returns `ok` or `degraded` |
| `GET` | `/health/live` | Liveness check — 200 while the process is alive |
| `GET` | `/health/ready` | Readiness check — 503 if DB / Redis / model not ready |
| `GET` | `/metrics` | Prometheus scrape endpoint |

### Score a transaction

```bash
curl -X POST http://localhost:8000/v1/transactions/score \
  -H "Authorization: Bearer dev_token_fraudshield_local_only" \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "txn_001",
    "user_id": "u_0001",
    "merchant_id": "m_crypto",
    "amount": 45000,
    "currency": "INR",
    "channel": "online",
    "ip_address": "185.220.101.5"
  }'
```

- `"dry_run": true` scores without persisting, counting toward velocity, or appearing in the Live Feed.
- An `Idempotency-Key: <key>` header makes the same key return the cached response (24 h Redis TTL).
- A repeated `transaction_id` with the same details returns the stored decision (header `X-Duplicate-Replay: true`) and writes nothing new. With different details it returns 409 `TRANSACTION_ID_CONFLICT`. A stored transaction without a decision (for example seeded data) is scored. Batch requests apply the same rules per item and report errors as codes, never exception text.
- One request scores a transaction at a time (a claim in `scoring_claims`). If scoring fails, the claim is released and a retry scores it; a claim left by a crashed process is taken over after 30 s by exactly one request. A request that finds another one still scoring waits up to 3 s for its decision, then returns 409 `TRANSACTION_PENDING` (batch items do not wait). Velocity counts each transaction once, after its decision is saved.
- `POST /v1/labels` with the value already stored returns `"status": "unchanged"`. A different value updates the label and keeps the old value, its time and its source in `fraud_label_history`.
- All amounts are normalised to INR before feature computation (`FX_USD`, `FX_EUR` in `.env`).

## Dashboard pages

| Page | Route | What it shows |
|---|---|---|
| Live Feed | `/` | SSE push stream — every scored transaction in real time, pause/resume |
| Investigate | `/investigate` | Unified analyst workbench: user search, transaction table, SHAP codes, tier controls, audit trail |
| Score Explainer | `/explainer` | Submit any transaction, see probability + SHAP feature contributions (always dry-run) |
| Model Performance | `/model` | Champion metrics, version list, promote button, retrain trigger |
| Drift Monitor | `/drift` | PSI bar chart per feature, retrain recommendation, last-run timestamp |

## PSI drift detection

The Population Stability Index (PSI) compares the last 7 days of transactions with a 60-day baseline across 11 features. When the maximum PSI exceeds 0.20, a retrain is queued automatically. PSI values are pushed to Prometheus for Grafana alert rules.

```console
# Inject Month-2 concept drift, then re-run the PSI report (real output, 2026-11-30)
$ python scripts/inject_drift.py
$ python scripts/check_drift.py

  hour_of_day          0.0908   stable
  velocity_1h          0.0557   stable
  amount_log           0.0106   stable
  ...                                      (11 features in total)

  Overall PSI:    0.1417  (threshold: 0.2)      # max is amount_zscore_proxy
  Recommendation: MONITOR
```

The built-in drift injection raises the maximum PSI to about 0.14 (MONITOR), not past the 0.20 retrain threshold: it mostly shifts features PSI does not monitor (device trust, IP history, amount ratio). Use `python scripts/retrain_loop.py --force true` to exercise the retrain path.

| PSI Range | Status | Action |
|---|---|---|
| < 0.10 | `STABLE` | No action |
| 0.10 – 0.20 | `MONITOR` | Increase monitoring frequency |
| > 0.20 | `RETRAIN_REQUIRED` | Auto-queue challenger training |

## MLOps loop

`retrain_loop.yml` is scheduled daily at 02:00 UTC and can be started by hand. Each run starts from scratch on a fresh runner: it generates synthetic data, trains a champion, injects drift and checks PSI. It trains a challenger only if PSI exceeds 0.20 or the run is forced; the built-in drift injection reaches about 0.14, so unforced runs stop there. Scheduled runs stopped on 18 October 2026, when GitHub disabled the schedule after 60 days without repository activity, and the 100 scheduled runs before that had all failed. Manual runs on 27 December 2026 passed. Each run writes `retrain_result.json` with PSI, saved and same-rows AUCs, the shared row count and the promotion result.

```
┌───────────┐   ┌────────────┐   ┌───────────┐   ┌────────────┐   ┌─────────────┐   ┌────────────┐
│ PSI Drift │ → │   Train    │ → │  Compare  │ → │  Promote   │ → │   Health    │ → │  Rollback  │
│  detect   │   │ Challenger │   │ AUC, same │   │  Champion  │   │    Check    │   │ to previous│
│           │   │            │   │   rows    │   │ if Δ≥−0.005│   │ offline+on  │   │ if failed  │
└───────────┘   └────────────┘   └───────────┘   └────────────┘   └─────────────┘   └────────────┘
```

### Manual scripts

```bash
python scripts/check_drift.py                    # PSI drift report
python scripts/inject_drift.py                   # simulate Month-2 concept drift
python scripts/retrain_loop.py                   # drift → train challenger → compare on the same rows → promote
python scripts/retrain_loop.py --force true      # retrain even if drift is within safe range
python scripts/auto_rollback.py                  # post-promotion offline + online health check
python scripts/auto_rollback.py --dry-run        # evaluate without rolling back
python scripts/compare_models.py --champion A --challenger B   # record a same-rows comparison for A/B
```

`retrain_result.json` is written after each run with PSI, the saved AUCs (reported only), the same-rows AUCs and row count (used for the decision), and the promotion result.

**Promotion compares models on the same rows.** A model's saved AUC is measured on the test split of the data it was trained on, so two saved AUCs come from different rows. On seeds 1–3, after drift injection, the saved AUCs of challenger and champion differed by +0.015, +0.018 and +0.013, but by only +0.0005, +0.0045 and +0.0019 when both were scored on the same rows. The retrain loop therefore scores both models on the current users that neither was fitted on (training or calibration users), promotes if the challenger is at most 0.005 below the champion there, and records both scores and the row count. If the champion's fitted users are not recorded (models saved before this change), it does not promote.

### GitHub Actions

| Workflow | Trigger | What it does |
|---|---|---|
| `test.yml` | Every push / PR | pytest + Redis integration tests |
| `retrain_loop.yml` | Daily 02:00 UTC (schedule stopped 18 Oct 2026; see above) + manual | On a fresh runner: seed synthetic data → train champion → inject drift → PSI check → only if PSI > 0.20 or forced: train challenger, compare on the same rows, promote; uploads the registry and `retrain_result.json` |
| `auto_rollback.yml` | After a successful retrain run + manual | Downloads that retrain run's registry, confirms it checks the champion named in `retrain_result.json`, runs the offline floors (the online Prometheus check skips in CI), rolls back to the previous champion on failure. Fails if the registry is missing; a manual run without a retrain run ID trains a stand-in model, labelled as such |

### Auto-retrain via the drift API

Set `DRIFT_AUTO_RETRAIN=true`. When `GET /v1/drift/report` returns `RETRAIN_REQUIRED`, a background retrain is automatically queued. Concurrent retrain requests (from drift or analyst) return 409. This path, like `POST /v1/model/retrain`, promotes the new model without comparing it with the champion.

### A/B champion and challenger

Set `CHALLENGER_MODEL_VERSION` and `CHALLENGER_TRAFFIC_PCT` in `.env`. The model poll thread (every 30s) auto-promotes the challenger only when a same-rows comparison is recorded for exactly that champion and challenger (by the retrain loop or `scripts/compare_models.py`) and the challenger leads by ≥ `AB_PROMOTE_THRESHOLD` (default `0.01`). Without a recorded comparison it does not promote.

## Auto-rollback

Every promotion saves the previous champion as `PREVIOUS`. The rollback script runs two checks in sequence; if either fails, the previous version is restored automatically.

| Check Mode | What it validates | Thresholds |
|---|---|---|
| **Offline check**: training metrics | Validates champion's training metrics against minimum floors. Catches dangerously weak models promoted by accident. | • AUC-ROC ≥ 0.70<br>• Precision ≥ 0.60 |
| **Online check** (Prometheus): live metrics | Queries live metrics over a 30-minute window. Catches miscalibrated or slow models that passed offline checks. | • Block-rate deviation ≤ 15pp from training fraud_rate<br>• SLA breach rate ≤ 5% |

| Check | Threshold | Notes |
|---|---|---|
| AUC-ROC (offline) | < 0.70 | Catastrophically weak model |
| Precision (offline) | < 0.60 | Too many false positives |
| Block rate deviation (online) | > 15 pp from training fraud_rate | Miscalibrated |
| SLA breach rate (online) | > 5% requests > 200 ms | Latency regression |

```console
# Real output (2026-12-27): a model retrained with its nine strongest features blanked
# (AUC 0.668 on held-out users, also when re-scored on real features), promoted to champion
$ python scripts/auto_rollback.py

Champion : v_degraded_genuine  AUC 0.6681  Precision 0.3509
Previous : v20261227_1614

Step 1/2  Offline metric check…
   auc_roc=0.6681 < floor 0.7
   precision=0.3509 < floor 0.6
Step 2/2  Online metric check (last 30m)…
  Prometheus unreachable — skipping online check

[WARN] 2 failure(s) detected - rollback required.
  [ok] Promoted v20261227_1614 to champion
 Rolled back to v20261227_1614
# exit code 2 (rolled back); --dry-run gives the same verdict and exit code without promoting
```

Exit codes: `0` = healthy, `2` = check failed and the previous champion was restored (or would be, with `--dry-run`), `3` = check failed and there is no previous champion, `1` = error.

## Prometheus metrics

| Metric | Type | Description |
|---|---|---|
| `fraudshield_decisions_total` | Counter | Per `decision` + `strategy` |
| `fraudshield_score` | Histogram | Raw fraud score distribution |
| `fraudshield_scoring_latency_seconds` | Histogram | End-to-end scoring time |
| `fraudshield_sla_breaches_total` | Counter | Decisions > 200 ms |
| `fraudshield_model_info` | Gauge | Currently loaded version + strategy |
| `fraudshield_psi_score` | Gauge | Per-feature PSI (Drift Monitor) |
| `fraudshield_score_by_variant_bucket` | Histogram | A/B score distribution per variant |

## Running tests

```bash
pytest tests/ -v --tb=short                   # unit + integration (no Redis needed)
docker-compose up -d redis
pytest tests/test_redis_features.py -v        # Redis velocity + idempotency tests
cd dashboard && npm test                      # frontend component tests (jsdom)
locust -f tests/locustfile.py --host http://localhost:8000   # load test
```

Test files: `test_api.py`, `test_scoring.py`, `test_repository.py`, `test_redis_features.py`, `test_scorer_properties.py`, `test_contract.py`, `test_training_hygiene.py`, `test_api_token.py`, `test_duplicates.py`, `test_scoring_claims.py`, `test_metric_reproducibility.py`, `test_promotion.py`. All pass on a fresh clone with no seeding (188 tests: 171 without Redis, plus 17 Redis tests that are skipped when Redis is not running). `tests/conftest.py` gives each test session its own temporary SQLite database, model registry and MLflow store, and points Redis at logical database 15 (`TEST_REDIS_URL` to change it), which it clears before and after the run, so tests never touch `local_store/` or your development Redis data.

## Key configuration (`.env`)

<details>
<summary><b>Full configuration table</b></summary>

| Variable | Default | Effect |
|---|---|---|
| `API_TOKEN` | `dev_token_...` | Bearer token for all API calls |
| `APP_ENV` | `production` | `development` relaxes the token check. Any other value, or unset, makes the API refuse to start (and answer 503) if `API_TOKEN` is empty, a default from this repo, or shorter than 32 characters. `.env.example` sets `development` for local use |
| `FRAUD_THRESHOLD` | `0.85` | Score ≥ this → block |
| `REVIEW_THRESHOLD` | `0.50` | Score ≥ this → review |
| `RATE_LIMIT_PER_SECOND` | `100` | Per-second burst limit (≈ 300/min per token sustained) |
| `DRIFT_AUTO_RETRAIN` | `false` | Auto-queue retrain on drift |
| `AB_PROMOTE_THRESHOLD` | `0.01` | Min same-rows AUC lead (recorded comparison) to auto-promote the A/B challenger |
| `CHALLENGER_MODEL_VERSION` | `` | Enable A/B routing |
| `CHALLENGER_TRAFFIC_PCT` | `0.0` | Fraction of traffic to challenger |
| `WEBHOOK_URL` | `` | POST target for fraud decisions |
| `WEBHOOK_EVENTS` | `block` | Which decisions trigger webhook (`block,review,allow`) |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `` | Enable OTel tracing (Jaeger) |
| `PSI_THRESHOLD` | `0.20` | PSI above this = RETRAIN_REQUIRED |
| `DRIFT_CHECK_WINDOW_DAYS` | `7` | Recency window for PSI |
| `MODEL_REGISTRY_PATH` | `local_store/model_registry` | Where versioned models live |
| `MLFLOW_TRACKING_URI` | `sqlite:///local_store/mlflow.db` | MLflow experiment tracking. MLflow 3 no longer accepts the old file store (`local_store/mlruns`); to keep old runs, use `mlflow migrate-filestore` |
| `USE_PU_LEARNING` | `false` | PU Learning for training with unlabeled negatives (opt-in) |
| `MLFLOW_DISABLE_TELEMETRY` | `true` in `.env.example`, the workflows and the Docker images | Turns off MLflow 3's usage telemetry |

**Upgrading an existing MLflow store from 2.x to 3.x.** Tested with a database created by MLflow 2.18.0:

- *SQLite tracking database* (local `sqlite:///...` or the Docker `mlflow-data` volume): MLflow 3.19 starts on it without `mlflow db upgrade`. On first start it migrates the schema in place and logs a warning; runs and metrics are kept. The migration is one-way: MLflow 2.18 then fails with `Can't locate revision`. Back the file up first. To choose when the migration happens, run `mlflow db upgrade <database_uri>` yourself before starting MLflow 3.
- *Old file store* (`local_store/mlruns`): MLflow 3 no longer opens it. Copy it into SQLite with `mlflow migrate-filestore --source local_store/mlruns --target sqlite:///local_store/mlflow.db`, or start fresh.
- *Docker MLflow server*: it accepts API requests only for the Host headers `mlflow:5000` and `localhost:<any port>` (`--allowed-hosts`). Other names, including `127.0.0.1`, get `403 Invalid Host header` on the API even though `/health` answers.

</details>

## Production-style features

Built and tested (locally and in CI); the project is not deployed anywhere:

- **Idempotency.** `Idempotency-Key` header deduplicates scoring requests in Redis (24h TTL). Safe to retry on network failure.
- **SCD Type-2 Audit Trail.** Every analyst override to `user_risk_tier` is append-only — full history queryable via `/v1/users/{id}/history`.
- **Hot Model Reload.** `POST /v1/model/reload` promotes a new champion without restarting. Zero-downtime model updates.
- **Health checks.** `/health/live` (liveness) and `/health/ready` (readiness) return the HTTP codes an orchestrator such as Kubernetes expects.
- **Rate Limiting.** 300 req/min per token with `X-RateLimit-*` response headers. `429` with Retry-After on breach.
- **Property-Based Tests.** Hypothesis generates 100 random feature vectors and asserts scoring invariants — score always in [0,1], decision always consistent.
- **OpenTelemetry.** Distributed tracing to Jaeger when `OTEL_EXPORTER_OTLP_ENDPOINT` is set. Zero-overhead when unset.
- **A/B Champion/Challenger.** Set `CHALLENGER_TRAFFIC_PCT` to route a fraction of traffic to a challenger. Auto-promotes only on a recorded same-rows comparison with a lead ≥ threshold.

## Path to production

Not built. The repository and event-publisher interfaces keep business logic separate from infrastructure, so these parts could be swapped without changing it. Of the right-hand column, only `RedisStreamsPublisher` exists in the code today:

| Component | MVP | | Production |
|---|---|---|---|
| Database | `SQLiteUserRepository` | → | `PostgreSQLUserRepository` |
| Event bus | `InMemoryPublisher` | → | `RedisStreamsPublisher` / Kafka |
| Model registry | Local files + MLflow | → | SageMaker Model Registry |
| Feature store | Redis dict | → | Feast / Tecton |
| Scheduler | GitHub Actions cron | → | Airflow DAG |
| Secrets | `.env` file | → | Vault / AWS Secrets Manager |
| Observability | Prometheus + Grafana | → | No change needed |

## Scaling the design (concept)

This section describes a design that has not been built. FraudShield runs as a single service on synthetic data; the sketch shows how the same parts could be wired for a bank's real payment volume.

```mermaid
flowchart LR
    PG["Payment gateway"] --> K["Kafka<br/>partitioned by card"]
    K --> SF["Stream features<br/>Flink + Redis"]
    SF --> SC["Scoring service<br/>ALLOW · REVIEW · BLOCK"]
    SC -->|"REVIEW"| AQ["Analyst queue<br/>audited overrides"]
    SC --> SN[("Feature snapshot<br/>at decision time")]
    CB["Chargebacks<br/>weeks later"] --> LS[("Label store")]
    AQ --> LS
    SN --> LS
    LS --> RT["Retrain on<br/>time-ordered splits"]
    RT --> SH["Shadow test<br/>on live traffic"]
    SH --> RG["Registry<br/>promote or roll back"]
    RG -.-> SC
```

Two design choices follow from the results above:

- **Every split is checked for leakage by a test, not by inspection.** The PU result looked like a win until test users were kept out of training, and `test_training_hygiene.py` now fails if one reaches it. At scale the same check would cover time order and labels joined at decision time.
- **Labels are joined to the features used at decision time.** Chargebacks arrive weeks later; joining them to recomputed features would leak information the model did not have when it decided.

| Requirement | Reason, from this project |
|---|---|
| Time-ordered train/test splits | Splits here are grouped by user but not by time, which real concept drift would exploit. |
| Point-in-time feature snapshots | Needed to join late chargebacks to what the model actually saw. |
| Shadow mode before any A/B traffic | The current A/B split lets a challenger make real decisions from the start. |
| Real labelled transactions | Every metric here is from synthetic data and likely optimistic. |
| Label-drift monitoring | PSI detects feature drift only; precision and recall can degrade while PSI stays stable. |

## Known limitations

- **PU learning is not better here.** with the leak fixed it scores slightly below the supervised model, and its calibrated scores stay below about 0.52, so with the configured thresholds it would never BLOCK (and REVIEW behaviour varies between runs). Keep `USE_PU_LEARNING=false` unless the thresholds are re-tuned for it.
- **Results depend on the generated dataset.** Seeds 1–10 (10 generated synthetic datasets) give 298,707–302,996 transactions and AUC-ROC 0.910–0.933, so a single run can sit about 0.01 above or below the median. The README reports medians and full ranges over these 10 generated synthetic datasets; ten is still a small sample, so the true spread may be somewhat wider. A run is reproducible from its seed and anchor (`seed_data.py --seed S --anchor-time T`). Without `--seed`, IDs are random and results differ slightly between runs.

- **Synthetic training data.** the model has not been validated on real-world production transactions. AUC-ROC 0.910–0.933 and BLOCK precision 0.92–0.96 are measured on 10 generated synthetic datasets and are likely optimistic. Real-world performance will differ until enough labelled chargebacks accumulate via `/v1/labels`.
- **Entity-grouped but not time-ordered splits.** the train/test split is grouped by `user_id` (closing entity leakage) but has no temporal boundary — no sort-then-cut on `created_at`, no `TimeSeriesSplit`. On the synthetic, roughly-stationary data this is nearly harmless, but on real data with evolving fraud, concept drift can leak across the boundary and inflate offline metrics. A temporal cutoff (train = past, test = future) should be layered on before real deployment.
- **No hyperparameter search.** model hyperparameters (tree depth, learning rate, estimator count) are fixed sane defaults, not searched. Formal model selection (grid / random / Bayesian) isn't run; on real data the optimal settings shift with the true fraud rate and should be tuned, ideally inside the retrain loop.
- **F1-based threshold selection vs asymmetric cost.** the training-time threshold maximises F1, which weights precision and recall equally. Fraud costs are asymmetric (a missed fraud costs more than a false decline), so the principled objective is F-beta (β > 1) or minimising expected cost directly, once real chargeback dollars are known. The configured BLOCK/REVIEW thresholds already reflect the asymmetry; the selection objective does not yet.
- **Static FX rates.** currency normalisation uses fixed exchange rates (`FX_USD`, `FX_EUR` env vars). Stale rates introduce a systematic amount bias in INR-normalised features, particularly `amount_zscore`.
- **There is no deployment pipeline.** The API has no Docker image. Docker Compose runs Redis, Postgres, Prometheus, Grafana, Jaeger and an MLflow server (built from `docker/Dockerfile.mlflow`). Two more Dockerfiles package training and the drift check, but Compose and CI do not use them, and `docker/Dockerfile.train` copies a `setup.py` that is not in the repo, so it does not build as written.
- **Velocity can miss a transaction after a crash.** With Redis on, velocity is counted after the decision is saved; if the process dies between saving the decision and counting it, that transaction is missing from the velocity counters.
- **Cold-start users.** new users have no velocity history (`velocity_*` = 0). The model falls back to merchant/channel/IP signals. Scores for first-time users are less reliable and tend toward the prior.
- **PSI detects feature drift, not label drift.** recall and precision degradation require human monitoring of analyst-labelled transactions. PSI can be stable while the model's discrimination deteriorates if fraud patterns change without distribution shift (concept drift with `P(x)` held fixed).

## Licence

The code and documentation are under the [Apache License 2.0](LICENSE).
