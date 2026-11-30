"""
Feature schema validation for training data (pandera).

NOTE: stand-in written while verifying the repo — the original file was never
committed because .gitignore's `data/` rule also matches `ml_pipeline/data/`.
Checks: every FeatureVector.FEATURE_NAMES column present, numeric, finite, no NaN.
"""
import numpy as np
import pandas as pd
import pandera as pa

from fraudshield_core.models import FeatureVector


def _schema() -> pa.DataFrameSchema:
    cols = {
        name: pa.Column(
            float, coerce=True, nullable=False,
            checks=pa.Check(lambda s: np.isfinite(s).all(), element_wise=False, error="non-finite value"),
        )
        for name in FeatureVector.FEATURE_NAMES
    }
    return pa.DataFrameSchema(cols, strict=False)


def validate_features(X: pd.DataFrame) -> pd.DataFrame:
    """Raise pandera.errors.SchemaError if X violates the feature schema."""
    return _schema().validate(X, lazy=False)
