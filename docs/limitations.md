# Limitations

## Synthetic data

The project uses synthetic data. This allows reproducibility and avoids privacy concerns, but it means model performance should not be interpreted as real-world evidence. A production-oriented research extension would require public or authorized procurement records.

## Simplified target label

The outcome is a binary delay label. Real procurement performance may involve multiple outcomes, including partial delivery, cost overrun, quality issues, contract modification, protest, termination, or emergency substitution.

## Limited feature scope

The current feature set excludes many real-world factors:

- contract text;
- solicitation requirements;
- supplier ownership or subcontractor networks;
- protest history;
- cybersecurity or compliance risk;
- commodity price movement;
- port congestion;
- weather events;
- geopolitical disruptions;
- fiscal-year budget constraints.

## Interpretability caution

Feature importance is not causal explanation. It can help analysts identify influential predictors, but it should not be used to conclude that a factor caused a delay.

## Governance caution

The model is a screening tool. It should not be used to automatically exclude suppliers or make binding procurement decisions. Any real deployment would require human review, data-quality controls, fairness assessment, documentation, and monitoring.

## Generalization

The synthetic generator reflects assumptions encoded by the developer. Real agencies, sectors, and procurement categories may have different delay patterns. External validation would be required before using the approach in practice.
