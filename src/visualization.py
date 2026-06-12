"""Visualization functions for BI-style model review."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_confusion_matrix(cm, output_path: Path) -> None:
    """Save a confusion-matrix plot."""

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm)
    ax.set_title("Improved Model Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1], labels=["On time", "Delayed"])
    ax.set_yticks([0, 1], labels=["On time", "Delayed"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_feature_importance(feature_importance: pd.DataFrame, output_path: Path, top_n: int = 12) -> None:
    """Save a top-feature-importance bar chart."""

    top = feature_importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["feature"], top["importance"])
    ax.set_title("Top Delay-Risk Drivers")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_risk_by_category(df: pd.DataFrame, output_path: Path) -> None:
    """Save observed delay rate by procurement category."""

    summary = df.groupby("category")["delayed"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(summary.index, summary.values)
    ax.set_title("Observed Delay Rate by Procurement Category")
    ax.set_xlabel("Delay rate")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_risk_by_supplier_history(df: pd.DataFrame, output_path: Path) -> None:
    """Save delay rate by supplier prior-late-rate bands."""

    working = df.copy()
    working["prior_late_band"] = pd.qcut(
        working["supplier_prior_late_rate"], q=5, labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"]
    )
    summary = working.groupby("prior_late_band", observed=True)["delayed"].mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(summary.index.astype(str), summary.values, marker="o")
    ax.set_title("Delay Rate by Supplier Prior Late History")
    ax.set_xlabel("Supplier prior late-rate band")
    ax.set_ylabel("Delay rate")
    fig.autofmt_xdate(rotation=20)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
