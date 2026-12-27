"""
ml_pipeline/training/train.py
──────────────────────────────
XGBoost model training with MLflow tracking.
Saves model artifact to local registry.

Run: python scripts/train_model.py
"""

import os
import pickle
import json
from datetime import datetime
from typing import Tuple, Optional

import uuid
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score,
    f1_score, precision_recall_curve
)
from scipy.stats import ks_2samp
import xgboost as xgb
import mlflow
import mlflow.xgboost

from fraudshield_core.config import config
from fraudshield_core.models import FeatureVector, ModelMetadata
from ml_pipeline.data.schema import validate_features


def split_by_user(X: pd.DataFrame, y: pd.Series, groups: np.ndarray):
    """70/15/15 train/validation/test split by user (positional indices into X)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, temp_idx = next(gss.split(X, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_rel, test_rel = next(gss2.split(X.iloc[temp_idx], y.iloc[temp_idx], groups[temp_idx]))
    return train_idx, temp_idx[val_rel], temp_idx[test_rel]


def train(X: pd.DataFrame, y: pd.Series,
          version: str = None,
          groups: np.ndarray = None) -> Tuple[object, ModelMetadata]:
    """
    Train XGBoost classifier. Track with MLflow. Save to registry.
    Uses GroupShuffleSplit when groups are provided to prevent entity leakage.
    Applies Platt scaling calibration and computes KS statistic.

    Returns (calibrated_model, metadata).
    """
    # Seconds plus a random suffix: two models trained in the same minute (e.g. the champion and the
    # challenger in one CI run) used to get the same name, and the second overwrote the first.
    version = version or f"v{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"

    # ── Pandera feature schema validation ─────────────────────
    # Catches NaNs, out-of-range values, and wrong column types
    # before any training computation starts.
    try:
        validate_features(X)
        print("  Schema validation: PASSED")
    except Exception as e:
        print(f"  Schema validation: FAILED - {e}")
        raise

    # ── Split ─────────────────────────────────────────────────
    fit_users = None
    if groups is not None:
        train_idx, val_idx, test_idx = split_by_user(X, y, groups)
        X_train, X_val, X_test = X.iloc[train_idx], X.iloc[val_idx], X.iloc[test_idx]
        y_train, y_val, y_test = y.iloc[train_idx], y.iloc[val_idx], y.iloc[test_idx]
        # training and calibration users: never use these to compare this model with another
        fit_users = sorted(set(map(str, groups[train_idx])) | set(map(str, groups[val_idx])))
    else:
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.30, random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
        )

    print(f"  Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")

    # ── MLflow tracking ───────────────────────────────────────
    from pathlib import Path as _Path
    _uri = config.MLFLOW_TRACKING_URI
    if not _uri.startswith(("http", "file:", "databricks", "sqlite", "postgresql")):
        _uri = _Path(_uri).resolve().as_uri()
    mlflow.set_tracking_uri(_uri)
    mlflow.set_experiment("fraudshield-cnp-detection")

    with mlflow.start_run(run_name=version):

        # ── Train ─────────────────────────────────────────────
        neg_count  = (y_train == 0).sum()
        pos_count  = (y_train == 1).sum()
        scale_pos  = neg_count / max(pos_count, 1)

        model = xgb.XGBClassifier(
            n_estimators      = 300,
            max_depth         = 6,
            learning_rate     = 0.05,
            subsample         = 0.8,
            colsample_bytree  = 0.8,
            scale_pos_weight  = scale_pos,
            use_label_encoder = False,
            eval_metric       = "logloss",
            random_state      = 42,
            verbosity         = 0,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        # ── Platt scaling calibration ─────────────────────────
        calibrated = CalibratedClassifierCV(model, cv="prefit", method="sigmoid")
        calibrated.fit(X_val, y_val)

        # ── Evaluate ──────────────────────────────────────────
        y_prob = calibrated.predict_proba(X_test)[:, 1]
        auc    = roc_auc_score(y_test, y_prob)

        # KS Statistic
        fraud_scores = y_prob[y_test == 1]
        legit_scores = y_prob[y_test == 0]
        ks_stat = float(ks_2samp(fraud_scores, legit_scores).statistic) if len(fraud_scores) > 0 and len(legit_scores) > 0 else 0.0

        # Find the threshold that maximises F1 on the VALIDATION set, then report
        # precision/recall/F1 at that threshold on the untouched test set.
        # (Choosing it on the test set would make the test metrics optimistic.)
        y_prob_val = calibrated.predict_proba(X_val)[:, 1]
        precisions, recalls, thresholds = precision_recall_curve(y_val, y_prob_val)
        f1_scores  = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-8)
        best_idx   = f1_scores.argmax()
        threshold  = float(thresholds[best_idx])

        if threshold >= 0.90:
            threshold = float(np.percentile(y_prob_val[y_val == 1], 15))
            threshold = round(max(0.30, min(threshold, 0.89)), 4)
            print(f"  [threshold] PR fallback applied -> {threshold:.4f}")

        y_pred = (y_prob >= threshold).astype(int)
        precision  = precision_score(y_test, y_pred, zero_division=0)
        recall_val = recall_score(y_test, y_pred, zero_division=0)
        f1         = f1_score(y_test, y_pred, zero_division=0)

        print(f"\n  Results:")
        print(f"    AUC-ROC:      {auc:.4f}")
        print(f"    KS Statistic: {ks_stat:.4f}")
        print(f"    Calibration:  platt")
        print(f"    Precision:    {precision:.4f}  (at threshold {threshold:.2f})")
        print(f"    Recall:       {recall_val:.4f}")
        print(f"    F1:           {f1:.4f}")

        mlflow.log_params({
            "version": version,
            "n_estimators": 300,
            "max_depth": 6,
            "threshold": threshold,
            "train_size": len(X_train),
            "fraud_rate": float(y.mean()),
            "calibration": "platt",
            "split_method": "GroupShuffleSplit" if groups is not None else "stratified",
        })
        mlflow.log_metrics({
            "auc_roc":      auc,
            "ks_statistic": ks_stat,
            "precision":    precision,
            "recall":       recall_val,
            "f1":           f1,
        })
        mlflow.xgboost.log_model(model, "model")

        metadata = ModelMetadata(
            version       = version,
            trained_at    = datetime.utcnow(),
            training_rows = len(X_train),
            fraud_rate    = float(y.mean()),
            auc_roc       = round(auc, 4),
            precision     = round(precision, 4),
            recall        = round(recall_val, 4),
            f1_score      = round(f1, 4),
            threshold     = round(threshold, 4),
            feature_names = FeatureVector.FEATURE_NAMES,
            is_champion   = False,
            ks_statistic  = round(ks_stat, 4),
            calibration   = "platt",
            fit_users     = fit_users,
        )

    return calibrated, metadata
