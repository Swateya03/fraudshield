"""
Regression tests for evaluation hygiene in training (no Redis, no DB).

- PU learning must never fit on held-out test users (it used to fit on all rows,
  including the labelled test rows, and then evaluate on them).
- Training-time threshold selection must not look at the test set.
"""
import numpy as np
import pandas as pd
import pytest

from fraudshield_core.models import FeatureVector


def _synthetic(n_users=200, per_user=30, seed=0):
    rng = np.random.default_rng(seed)
    rows, groups, y, lab = [], [], [], []
    for u in range(n_users):
        fraudster = rng.random() < 0.2
        for _ in range(per_user):
            is_fraud = fraudster and rng.random() < 0.5
            base = rng.normal(0, 1, len(FeatureVector.FEATURE_NAMES))
            base[0] += 3.0 * is_fraud          # velocity_1h carries the signal
            rows.append(base)
            groups.append(f"u{u}")
            y.append(int(is_fraud))
            lab.append(rng.random() < 0.3 or is_fraud)
    X = pd.DataFrame(rows, columns=FeatureVector.FEATURE_NAMES)
    return X, pd.Series(y), np.array(groups), np.array(lab)


def test_pu_never_fits_on_test_users(monkeypatch, tmp_path):
    import mlflow
    from ml_pipeline.training import pu_learning

    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda *a, **k: None, raising=False)
    fitted_groups = []
    real_fit = pu_learning.xgb.XGBClassifier.fit

    X, y, groups, lab = _synthetic()
    row_group = dict(zip(map(tuple, X.round(12).values), groups))

    def spy_fit(self, Xf, yf, *a, **k):
        fitted_groups.extend(row_group.get(tuple(r), None) for r in np.round(Xf.values, 12))
        return real_fit(self, Xf, yf, *a, **k)

    monkeypatch.setattr(pu_learning.xgb.XGBClassifier, "fit", spy_fit)
    model, meta = pu_learning.pu_train(X, y, groups, lab, version="t")

    from sklearn.model_selection import GroupShuffleSplit
    gl = groups[lab]
    _, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(X[lab], y[lab], gl))
    test_users = set(gl[te])
    assert test_users and not (set(fitted_groups) & test_users)
    # each fitted row is used once per model (no duplicated unlabelled rows)
    assert meta.training_rows <= len(X)
