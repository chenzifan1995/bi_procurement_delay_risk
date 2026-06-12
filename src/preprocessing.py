"""Preprocessing utilities for procurement risk modeling."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "delayed"
ID_COLUMN = "award_id"

BASE_NUMERIC_FEATURES = [
    "competition_level",
    "emergency_flag",
    "domestic_supplier",
    "award_amount",
    "planned_delivery_days",
    "supplier_prior_late_rate",
    "supplier_capacity_index",
    "delivery_distance_miles",
    "market_disruption_index",
]

CATEGORICAL_FEATURES = ["category", "supplier_size", "contract_type"]

ENGINEERED_FEATURES = [
    "log_award_amount",
    "supplier_reliability_score",
    "complexity_index",
    "competition_pressure",
    "disruption_exposure",
]


def add_bi_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add transparent BI-style risk features.

    These features are intentionally simple and explainable. They represent the
    kind of derived fields a BI analyst might create before model development.
    """

    out = df.copy()
    out["log_award_amount"] = np.log1p(out["award_amount"])
    out["supplier_reliability_score"] = (
        1 - out["supplier_prior_late_rate"]
    ) * out["supplier_capacity_index"]
    out["complexity_index"] = (
        0.35 * out["log_award_amount"].rank(pct=True)
        + 0.35 * out["planned_delivery_days"].rank(pct=True)
        + 0.30 * out["delivery_distance_miles"].rank(pct=True)
    )
    out["competition_pressure"] = 1 / (1 + out["competition_level"])
    out["disruption_exposure"] = out["market_disruption_index"] * (1 + out["emergency_flag"])
    return out


def get_feature_lists(use_engineered: bool) -> Tuple[List[str], List[str]]:
    """Return numeric and categorical feature lists."""

    numeric = BASE_NUMERIC_FEATURES.copy()
    if use_engineered:
        numeric.extend(ENGINEERED_FEATURES)
    return numeric, CATEGORICAL_FEATURES.copy()


def build_preprocessor(use_engineered: bool) -> ColumnTransformer:
    """Build a sklearn column transformer."""

    numeric_features, categorical_features = get_feature_lists(use_engineered)
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([("scaler", StandardScaler())]), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )


def split_xy(df: pd.DataFrame, use_engineered: bool):
    """Separate features and target."""

    working = add_bi_features(df) if use_engineered else df.copy()
    numeric_features, categorical_features = get_feature_lists(use_engineered)
    feature_cols = numeric_features + categorical_features
    return working[feature_cols], working[TARGET]
