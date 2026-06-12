# BI Procurement Delay Risk

## Project overview

`bi_procurement_delay_risk` is a focused Business Intelligence research prototype for predicting **public procurement delivery-delay risk** from contract, supplier, and supply-chain indicators. The project is intentionally narrow: it does not attempt to build a full procurement platform. Instead, it demonstrates how a BI practitioner can translate a real decision-support problem into a reproducible analytics workflow that runs on a normal laptop.

The prototype creates a synthetic but realistic procurement dataset, builds a baseline model and an improved model, evaluates both with standard classification metrics, and generates BI-style visual outputs that help analysts understand where delay risk is concentrated.

## Research problem

Public agencies and large public-service organizations depend on reliable procurement to deliver infrastructure, emergency supplies, health services, IT modernization, and other critical services. Delays in contract fulfillment can increase costs, weaken service continuity, and reduce the effectiveness of public programs.

This repository studies one specific research problem:

> Can lightweight Business Intelligence and machine-learning methods identify procurement awards with elevated risk of delivery delay early enough to support analyst review and mitigation?

The model predicts whether a procurement award is likely to experience a significant delay using structured features such as procurement category, supplier history, award amount, competition level, delivery distance, emergency flag, prior late rate, and market disruption index.

## Why the topic matters

Procurement delay risk is a practical public-sector BI problem because it connects data integration, operational analytics, risk scoring, and interpretable reporting. A useful prototype must be transparent enough for decision makers, simple enough to maintain, and reproducible enough for research review.

The project aligns with current U.S. public-interest priorities around supply-chain resilience, public spending transparency, and evidence-based procurement oversight. It uses open-data-inspired fields and can be adapted to public award datasets such as USAspending.gov without claiming to represent any real agency or contractor.

## Repository structure

```text
bi_procurement_delay_risk/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
git clone <your-repo-url>
cd bi_procurement_delay_risk
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start

Run the complete reproducible experiment:

```bash
python experiments/run_experiment.py
```

Run basic tests:

```bash
python -m pytest tests
```

The experiment will create:

```text
outputs/
  synthetic_procurement_data.csv
  metrics.json
  risk_scores.csv
  confusion_matrix.png
  feature_importance.png
  risk_by_category.png
  risk_by_supplier_history.png
```

## Methodology summary

The prototype compares two approaches:

1. **Baseline method**: a transparent supplier-history BI rule using prior late rate, emergency flag, and market disruption.
2. **Improved method**: Random Forest classifier with engineered BI risk features, including supplier reliability score, normalized award amount, complexity index, competition pressure, and disruption exposure.

The evaluation reports:

- Accuracy
- Precision
- Recall
- F1 score
- ROC-AUC
- Confusion matrix
- Top feature importances for interpretability

The improved model is not assumed to be universally better. The experiment reports metrics honestly and saves outputs so the result can be inspected and reproduced.

## Example output

A typical run prints a comparison like this:

```text
Model comparison
----------------
Baseline BI Rule:       F1 = 0.30, ROC-AUC = 0.58
Improved Random Forest: F1 = 0.42, ROC-AUC = 0.67

Saved outputs to: outputs/
```

Exact values may differ slightly by Python and library versions, but the random seed is fixed for reproducibility.

## Limitations

- The dataset is synthetic and does not represent real contractors, agencies, or awards.
- Delay risk is simplified into a binary label.
- The model does not include contract text, supplier ownership, cybersecurity risk, legal protests, or macroeconomic time-series data.
- Feature importance is useful for screening but should not be treated as causal evidence.
- The prototype is designed for research and demonstration, not automated procurement decision making.

See `docs/limitations.md` for a fuller discussion.

## Future work

- Replace the synthetic data generator with a public-data ingestion module.
- Add time-aware validation to test generalization across fiscal years.
- Add fairness and disparate-impact checks across supplier-size groups.
- Add text features from solicitation or award descriptions.
- Build a lightweight dashboard interface for procurement analysts.
- Compare additional interpretable models such as calibrated gradient boosting or rule lists.

## Disclaimer

This repository is a research prototype. It is intended to demonstrate a reproducible technical approach to BI-driven procurement risk analytics. It should not be used as a production system or as the sole basis for procurement decisions.
