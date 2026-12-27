"""
scripts/verify_metrics.py
─────────────────────────
Re-trains the supervised and the PU-learning model with the repo's own code and
prints every metric the README quotes, so the numbers can be reproduced:

    python scripts/seed_data.py          # deterministic synthetic data (seeds fixed)
    python scripts/verify_metrics.py     # writes local_store/verified_metrics.json

Each model is scored on its own held-out test USERS (never seen in training).
For a like-for-like comparison both models are also scored on the users that are
in BOTH test sets (so neither model trained on them).
All numbers are on synthetic data.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml_pipeline.training.dataset import build_full_dataset, build_training_dataset  # noqa: E402
from ml_pipeline.training.pu_learning import pu_train  # noqa: E402
from ml_pipeline.training.train import train  # noqa: E402

BLOCK, REVIEW = 0.85, 0.50


def metrics(y, p):
    y = np.asarray(y)
    out = {"n": int(len(y)), "fraud_rate": round(float(y.mean()), 4),
           "auc_roc": round(roc_auc_score(y, p), 4), "auc_pr": round(average_precision_score(y, p), 4)}
    for thr, name in ((BLOCK, "block"), (REVIEW, "review")):
        pred = (p >= thr).astype(int)
        out[f"precision@{name}"] = round(precision_score(y, pred, zero_division=0), 4)
        out[f"recall@{name}"] = round(recall_score(y, pred, zero_division=0), 4)
        out[f"fpr@{name}"] = round(float(((pred == 1) & (y == 0)).sum() / max(1, (y == 0).sum())), 4)
    out["max_score"] = round(float(np.max(p)), 4)
    return out


def standard_test_users(X, y, groups):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    _, tmp = next(gss.split(X, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    _, te = next(gss2.split(X.iloc[tmp], y.iloc[tmp], groups[tmp]))
    return set(groups[tmp][te])  # same split as ml_pipeline/training/train.py


def pu_test_users(X, y, groups, is_labeled):
    gl = groups[is_labeled]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    _, te = next(gss.split(X[is_labeled], y[is_labeled], gl))
    return set(gl[te])  # same split as ml_pipeline/training/pu_learning.py


def compute_metrics() -> dict:
    X, y, groups = build_training_dataset()
    std_model, _ = train(X, y, groups=groups, version="verify_standard")
    Xf, yf, gf, lab = build_full_dataset()
    pu_model, _ = pu_train(Xf, yf, gf, lab, version="verify_pu")

    std_users = standard_test_users(X, y, groups)
    pu_users = pu_test_users(Xf, yf, gf, lab)
    both = std_users & pu_users

    m_std = np.isin(groups, list(std_users))
    Xl, yl, gl = Xf[lab], yf[lab], gf[lab]
    m_pu = np.isin(gl, list(pu_users))
    m_both = np.isin(groups, list(both))

    res = {
        "supervised_own_test": metrics(y[m_std], std_model.predict_proba(X[m_std])[:, 1]),
        "pu_own_test": metrics(yl[m_pu], pu_model.predict_proba(Xl[m_pu])[:, 1]),
        "common_test_users": len(both),
        "supervised_common_test": metrics(y[m_both], std_model.predict_proba(X[m_both])[:, 1]),
        "pu_common_test": metrics(y[m_both], pu_model.predict_proba(X[m_both])[:, 1]),
        "thresholds": {"block": BLOCK, "review": REVIEW},
        "note": "synthetic data; test users never used for fitting, calibration or threshold choice",
    }
    return res


def main():
    res = compute_metrics()
    out = Path(sys.argv[sys.argv.index("--output") + 1]) if "--output" in sys.argv else Path("local_store/verified_metrics.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
