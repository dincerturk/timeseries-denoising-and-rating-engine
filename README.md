# Automated Time-Series Telemetry Ingestion & Numerical Trend Engine

An end-to-end data engineering and statistical modeling pipeline designed to ingest high-frequency multi-source time-series data, normalize signals against opponent/external variance using iterative polynomial curve fitting, and reverse-engineer proprietary performance rating indices.

## System Architecture

```text
[Multi-Source APIs & Automation] 
        │
        ▼
[Python Async ETL & Caching Layer] ──► [Normalized MySQL Schema]
        │
        ▼
[Iterative Polynomial Denoising (Degree-6)] ──► [Opponent-Adjusted Signal]
        │
        ▼
[Ridge Regression & Walk-Forward Validation] ──► [Predictive Rating & Diagnostics]
```

## Key Engineering Highlights

* **Automated ETL & Resilience:** Built asynchronous ingestion pipelines with persistent session caching and automated database backup routines to handle multi-source event and granular time-series metrics.
* **Opponent-Adjusted Signal Denoising:** Implemented iterative polynomial curve fitting with adaptive regularization ($\lambda$) to filter external opponent strength bias and regime shifts from raw performance ratings.
* **Reverse-Engineering & Positional Weighting:** Trained a multi-feature Ridge regression ($L_2$) model combining per-90 positional metrics and efficiency ratios, achieving **$R^2 > 0.81$** and near-zero bias (**$-0.0007$**) on unseen out-of-sample leagues.
* **Leakage-Free Validation:** Designed walk-forward horizon calibration and 5-fold cross-validation routines to evaluate out-of-sample stability without temporal data leakage.

## Tech Stack

* **Languages & Databases:** Python (NumPy, SciPy), MySQL, PHP, SQL
* **Modeling & Validation:** Ridge/Lasso Regularization, Polynomial Curve Fitting, Walk-Forward Backtesting, K-Fold Cross-Validation
* **Automation:** REST APIs, Playwright
