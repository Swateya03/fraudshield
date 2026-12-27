"""
Same-rows model comparison.

Saved AUCs (metadata.auc_roc) are each measured on the test split of the data that model was trained
on, so two saved AUCs come from different rows and are not comparable. Here both models are scored on
the same current rows: the users in the current dataset that neither model was fitted on (training or
calibration). For a challenger trained on the current data this is its own held-out test users minus
every user the champion was fitted on.
"""

from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MIN_POSITIVES = 5   # fewer frauds than this on the shared rows: no decision


class ComparisonUnavailable(Exception):
    """A fair same-rows comparison cannot be made (e.g. unknown fit users, too few rows)."""


def same_rows_comparison(champion_model, champion_version: str, champion_fit_users: Optional[set],
                         challenger_model, challenger_version: str, challenger_fit_users: Optional[set],
                         X: pd.DataFrame, y: pd.Series, groups: np.ndarray) -> dict:
    if champion_version == challenger_version:
        raise ComparisonUnavailable(f"champion and challenger are the same version ({champion_version})")
    if champion_fit_users is None:
        raise ComparisonUnavailable(f"fit users of {champion_version} are not recorded")
    if challenger_fit_users is None:
        raise ComparisonUnavailable(f"fit users of {challenger_version} are not recorded")
    users = np.asarray(groups).astype(str)
    excluded = set(champion_fit_users) | set(challenger_fit_users)
    mask = ~np.isin(users, list(excluded))
    Xe, ye = X.loc[mask], np.asarray(y)[mask]
    n_pos, n_neg = int(ye.sum()), int(len(ye) - ye.sum())
    if n_pos < MIN_POSITIVES or n_neg == 0:
        raise ComparisonUnavailable(f"too few shared rows: {n_pos} fraud, {n_neg} legitimate")
    champ_auc = float(roc_auc_score(ye, champion_model.predict_proba(Xe)[:, 1]))
    chal_auc = float(roc_auc_score(ye, challenger_model.predict_proba(Xe)[:, 1]))
    return {
        "champion_version":         champion_version,
        "challenger_version":       challenger_version,
        "champion_auc_same_rows":   round(champ_auc, 6),
        "challenger_auc_same_rows": round(chal_auc, 6),
        "delta":                    round(chal_auc - champ_auc, 6),
        "n_rows":                   int(len(ye)),
        "n_users":                  int(len(set(users[mask]))),
        "n_positive":               n_pos,
        "compared_at":              datetime.utcnow().isoformat(),
        "method":                   "same current rows; users fitted by either model excluded",
    }
