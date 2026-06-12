"""Run the complete reproducible procurement delay-risk experiment."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import build_baseline_model
from src.data_generator import GeneratorConfig, generate_procurement_data, train_test_split_by_id
from src.evaluation import (
    build_risk_score_table,
    evaluate_classifier,
    get_confusion_matrix,
    get_feature_importance,
)
from src.model import build_improved_model
from src.preprocessing import split_xy, add_bi_features
from src.visualization import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_risk_by_category,
    plot_risk_by_supplier_history,
)


def main() -> None:
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    df = generate_procurement_data(GeneratorConfig(n_records=5000, random_state=42))
    df.to_csv(output_dir / "synthetic_procurement_data.csv", index=False)

    train_df, test_df = train_test_split_by_id(df, test_fraction=0.25)

    X_train_base, y_train = split_xy(train_df, use_engineered=False)
    X_test_base, y_test = split_xy(test_df, use_engineered=False)

    baseline = build_baseline_model()
    baseline.fit(X_train_base, y_train)
    baseline_metrics = evaluate_classifier(baseline, X_test_base, y_test)

    X_train_improved, y_train_improved = split_xy(train_df, use_engineered=True)
    X_test_improved, y_test_improved = split_xy(test_df, use_engineered=True)

    improved = build_improved_model()
    improved.fit(X_train_improved, y_train_improved)
    improved_metrics = evaluate_classifier(improved, X_test_improved, y_test_improved)

    metrics = {
        "baseline_logistic_regression": baseline_metrics,
        "improved_random_forest_with_bi_features": improved_metrics,
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    risk_scores = build_risk_score_table(improved, X_test_improved, test_df["award_id"])
    risk_scores.to_csv(output_dir / "risk_scores.csv", index=False)

    cm = get_confusion_matrix(improved, X_test_improved, y_test_improved)
    feature_importance = get_feature_importance(improved)
    feature_importance.to_csv(output_dir / "feature_importance.csv", index=False)

    plot_confusion_matrix(cm, output_dir / "confusion_matrix.png")
    plot_feature_importance(feature_importance, output_dir / "feature_importance.png")
    plot_risk_by_category(df, output_dir / "risk_by_category.png")
    plot_risk_by_supplier_history(add_bi_features(df), output_dir / "risk_by_supplier_history.png")

    print("Model comparison")
    print("----------------")
    print(f"Baseline BI Rule:       F1 = {baseline_metrics['f1']:.3f}, ROC-AUC = {baseline_metrics['roc_auc']:.3f}")
    print(f"Improved Random Forest:       F1 = {improved_metrics['f1']:.3f}, ROC-AUC = {improved_metrics['roc_auc']:.3f}")
    print(f"\nSaved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
