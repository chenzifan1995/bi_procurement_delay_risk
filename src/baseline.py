"""Baseline procurement delay-risk model."""

from __future__ import annotations

import numpy as np
import pandas as pd


class SupplierHistoryRuleBaseline:
    """A transparent BI-rule baseline for delay-risk screening.

    The baseline intentionally uses only a small number of intuitive signals:
    supplier prior late rate, emergency procurement flag, and market disruption.
    This represents a common first-pass BI rule before building a richer model.
    """

    def __init__(self, threshold: float = 0.36):
        self.threshold = threshold
        self.is_fitted_ = False

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit method included for sklearn-like compatibility."""
        self.is_fitted_ = True
        return self

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        raw = (
            0.62 * X["supplier_prior_late_rate"].to_numpy()
            + 0.16 * X["emergency_flag"].to_numpy()
            + 0.22 * X["market_disruption_index"].to_numpy()
        )
        return np.clip(raw, 0, 1)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return two-column probabilities for compatibility with sklearn metrics."""
        scores = self._score(X)
        return np.column_stack([1 - scores, scores])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict delay class using a fixed analyst-review threshold."""
        return (self._score(X) >= self.threshold).astype(int)


def build_baseline_model() -> SupplierHistoryRuleBaseline:
    """Build the transparent rule-based baseline model."""

    return SupplierHistoryRuleBaseline(threshold=0.36)
