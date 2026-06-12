"""Model evaluation utilities."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classifier(model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    """Evaluate a fitted classifier with common classification metrics."""

    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    else:
        y_score = y_pred

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_score)),
    }


def get_confusion_matrix(model, X_test: pd.DataFrame, y_test: pd.Series) -> np.ndarray:
    """Return a 2x2 confusion matrix."""

    return confusion_matrix(y_test, model.predict(X_test))


def build_risk_score_table(model, X: pd.DataFrame, award_ids: pd.Series) -> pd.DataFrame:
    """Create award-level risk scores for downstream BI review."""

    scores = model.predict_proba(X)[:, 1]
    table = pd.DataFrame({"award_id": award_ids.values, "delay_risk_score": scores})
    table["risk_band"] = pd.cut(
        table["delay_risk_score"],
        bins=[-0.001, 0.35, 0.65, 1.001],
        labels=["low", "medium", "high"],
    )
    return table.sort_values("delay_risk_score", ascending=False)


def get_feature_importance(model) -> pd.DataFrame:
    """Extract feature importances from a fitted sklearn pipeline."""

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_
    return (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
