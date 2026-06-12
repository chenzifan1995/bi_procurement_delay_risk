"""Basic tests for the procurement delay-risk prototype."""

from src.data_generator import GeneratorConfig, generate_procurement_data
from src.preprocessing import add_bi_features, split_xy
from src.baseline import build_baseline_model
from src.model import build_improved_model


def test_data_generator_shape_and_target():
    df = generate_procurement_data(GeneratorConfig(n_records=200, random_state=123))
    assert len(df) == 200
    assert "delayed" in df.columns
    assert set(df["delayed"].unique()).issubset({0, 1})


def test_engineered_features_created():
    df = generate_procurement_data(GeneratorConfig(n_records=100, random_state=123))
    enriched = add_bi_features(df)
    expected_cols = {
        "log_award_amount",
        "supplier_reliability_score",
        "complexity_index",
        "competition_pressure",
        "disruption_exposure",
    }
    assert expected_cols.issubset(set(enriched.columns))


def test_models_fit_small_sample():
    df = generate_procurement_data(GeneratorConfig(n_records=300, random_state=123))

    X_base, y = split_xy(df, use_engineered=False)
    baseline = build_baseline_model()
    baseline.fit(X_base, y)
    assert len(baseline.predict(X_base.head(5))) == 5

    X_imp, y_imp = split_xy(df, use_engineered=True)
    improved = build_improved_model()
    improved.fit(X_imp, y_imp)
    assert len(improved.predict(X_imp.head(5))) == 5
