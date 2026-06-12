# Methodology

## 1. Research design

This project studies one decision-support task: early identification of procurement awards that may experience delivery delay. The task is framed as binary classification because the primary business question is whether an analyst should review an award as elevated risk before operational disruption occurs.

The prototype is designed around Business Intelligence principles:

- measurable operational outcome;
- transparent structured features;
- reproducible data pipeline;
- baseline comparison;
- practical evaluation metrics;
- visual summaries for analyst review.

## 2. Data strategy

The repository uses synthetic data because it must run immediately without requiring private procurement records. The synthetic generator is open-data-inspired but does not represent any real contractor, award, agency, or transaction.

Each record contains procurement features commonly relevant to delay-risk analysis:

- procurement category;
- supplier size;
- contract type;
- award amount;
- planned delivery window;
- competition level;
- emergency procurement flag;
- domestic supplier indicator;
- supplier prior-late-rate proxy;
- supplier capacity index;
- delivery distance;
- market disruption index.

The target variable is `delayed`, a synthetic binary indicator generated from a known risk process. Higher risk is associated with prior supplier lateness, lower capacity, emergency conditions, larger or more complex awards, long-distance delivery, market disruption, and category-specific complexity.

## 3. Baseline method

The baseline is a transparent supplier-history BI rule. It uses only supplier prior late rate, emergency procurement flag, and market disruption index. This method provides a realistic first-pass reference point because many operational BI teams begin with threshold rules before adding richer feature engineering and machine learning.

## 4. Improved method

The improved model is a Random Forest classifier using both original variables and engineered BI features:

- `log_award_amount`: reduces skew in award values;
- `supplier_reliability_score`: combines low prior lateness and high supplier capacity;
- `complexity_index`: summarizes award size, delivery duration, and distance;
- `competition_pressure`: represents lower competition as higher pressure;
- `disruption_exposure`: combines market disruption and emergency procurement.

Random Forest is selected because it is lightweight, can capture nonlinear feature interactions, and provides feature importance values that are useful for analyst review.

## 5. Evaluation

The experiment uses a deterministic train/test split and reports:

- accuracy;
- precision;
- recall;
- F1 score;
- ROC-AUC;
- confusion matrix.

F1 and recall are particularly relevant because missed high-risk awards can be costly in public-service contexts. Precision also matters because excessive false alarms can overwhelm procurement analysts.

## 6. Reproducibility

The random seed is fixed in the data generator and model. Running the following command rebuilds the dataset, trains both models, evaluates them, and saves visual outputs:

```bash
python experiments/run_experiment.py
```

## 7. Interpretation

The prototype saves feature importance, risk-score tables, and summary charts. These outputs are intended to support a BI workflow in which analysts review high-risk awards, inspect the major drivers, and decide whether further operational follow-up is appropriate.

The model is not designed to automatically approve, reject, or penalize any supplier.
