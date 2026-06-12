"""Improved procurement delay-risk model."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_improved_model() -> Pipeline:
    """Build an improved model using engineered BI risk features.

    Random Forest is used because it is lightweight, handles nonlinear
    interactions, and provides feature importance for analyst review.
    """

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(use_engineered=True)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=9,
                    min_samples_leaf=15,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
