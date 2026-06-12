"""Synthetic procurement data generator.

The generator is designed to mimic common public-procurement BI fields without
using any real contractor, award, or agency data. It creates a binary target:
`delayed`, meaning whether a delivery is expected to exceed the planned window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GeneratorConfig:
    """Configuration for synthetic procurement data generation."""

    n_records: int = 5000
    random_state: int = 42


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def generate_procurement_data(config: GeneratorConfig = GeneratorConfig()) -> pd.DataFrame:
    """Generate a synthetic procurement-delay-risk dataset.

    Parameters
    ----------
    config:
        Generator settings including row count and random seed.

    Returns
    -------
    pandas.DataFrame
        Synthetic procurement award records with features and target label.
    """

    rng = np.random.default_rng(config.random_state)
    n = config.n_records

    categories = np.array([
        "medical_supplies",
        "it_services",
        "construction",
        "transportation",
        "facility_services",
        "emergency_equipment",
    ])
    category = rng.choice(categories, size=n, p=[0.18, 0.20, 0.17, 0.14, 0.18, 0.13])

    supplier_size = rng.choice(["small", "medium", "large"], size=n, p=[0.42, 0.36, 0.22])
    contract_type = rng.choice(["fixed_price", "cost_reimbursement", "time_materials"], size=n, p=[0.58, 0.17, 0.25])
    competition_level = rng.integers(1, 8, size=n)
    emergency_flag = rng.binomial(1, 0.16, size=n)
    domestic_supplier = rng.binomial(1, 0.78, size=n)

    award_amount = np.exp(rng.normal(11.4, 1.05, size=n)).round(2)
    planned_delivery_days = rng.integers(20, 240, size=n)
    supplier_prior_late_rate = rng.beta(2.1, 7.2, size=n)
    supplier_capacity_index = np.clip(rng.normal(0.63, 0.18, size=n), 0.05, 0.98)
    delivery_distance_miles = np.clip(rng.gamma(3.0, 180.0, size=n), 15, 3000).round(1)
    market_disruption_index = np.clip(rng.normal(0.35, 0.20, size=n), 0.0, 1.0)

    category_risk = pd.Series(category).map({
        "medical_supplies": 0.38,
        "it_services": 0.24,
        "construction": 0.50,
        "transportation": 0.41,
        "facility_services": 0.22,
        "emergency_equipment": 0.47,
    }).to_numpy()

    contract_risk = pd.Series(contract_type).map({
        "fixed_price": -0.15,
        "cost_reimbursement": 0.20,
        "time_materials": 0.12,
    }).to_numpy()

    size_risk = pd.Series(supplier_size).map({"small": 0.18, "medium": 0.05, "large": -0.04}).to_numpy()

    log_amount = np.log1p(award_amount)
    risk_logit = (
        -1.35
        + 2.45 * supplier_prior_late_rate
        - 1.65 * supplier_capacity_index
        + 0.35 * emergency_flag
        + 0.75 * market_disruption_index
        + 0.00018 * delivery_distance_miles
        + 0.14 * (log_amount - log_amount.mean())
        - 0.07 * competition_level
        - 0.18 * domestic_supplier
        + category_risk
        + contract_risk
        + size_risk
    )
    delay_probability = _sigmoid(risk_logit)
    delayed = rng.binomial(1, delay_probability)

    expected_delay_days = np.maximum(
        0,
        rng.normal(8, 6, size=n)
        + 28 * delayed
        + 14 * supplier_prior_late_rate
        + 10 * market_disruption_index
        - 8 * supplier_capacity_index,
    ).round(1)

    df = pd.DataFrame({
        "award_id": [f"SYN-{i:06d}" for i in range(1, n + 1)],
        "category": category,
        "supplier_size": supplier_size,
        "contract_type": contract_type,
        "competition_level": competition_level,
        "emergency_flag": emergency_flag,
        "domestic_supplier": domestic_supplier,
        "award_amount": award_amount,
        "planned_delivery_days": planned_delivery_days,
        "supplier_prior_late_rate": supplier_prior_late_rate.round(4),
        "supplier_capacity_index": supplier_capacity_index.round(4),
        "delivery_distance_miles": delivery_distance_miles,
        "market_disruption_index": market_disruption_index.round(4),
        "expected_delay_days": expected_delay_days,
        "delayed": delayed,
    })
    return df


def train_test_split_by_id(df: pd.DataFrame, test_fraction: float = 0.25) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically split data by row order after shuffling in generator."""

    split_index = int(len(df) * (1 - test_fraction))
    return df.iloc[:split_index].copy(), df.iloc[split_index:].copy()
