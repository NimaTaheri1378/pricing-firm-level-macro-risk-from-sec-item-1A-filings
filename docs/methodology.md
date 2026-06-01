# Methodology

The pipeline constructs a point-in-time firm-topic exposure matrix from SEC Item 1A
risk-factor disclosures. Each exposure becomes active only after the SEC acceptance
date when available, with filing date as the fallback, and is merged into CRSP
monthly observations through Compustat and CCM identifiers.

Accounting controls are merged with a six-month availability lag from Compustat
annual filing dates, then mapped through CCM link dates before they enter the
monthly return-prediction panel. The panel also records month-to-month changes in
each active topic exposure so 10-Q updates can be tested separately from exposure
levels. Fama-French factors are pulled from the Kenneth French Data Library and
merged at month end so predictive tests can use excess returns and factor-adjusted
portfolio alphas.

The primary implementation uses sentence embeddings plus a transparent taxonomy.
Item 1A sentences are embedded with `sentence-transformers`, taxonomy seed phrases
are embedded into the same space, and topic exposure is based on similarity to the
topic seed vectors. The seed-count scorer is retained in the same output table as
a transparent robustness and fallback measure.

Baseline tests include sample and topic-validation tables, cross-sectional return
regressions, rank information coefficients, exposure-sorted portfolio spreads,
event-month response tables for large macro shocks, sparse daily event-window
panels around the largest macro shocks, crisis-period and size-sample robustness
slices, sparse predictive models with temporal train/test discipline, an optional
LightGBM challenger, and a CUDA-backed PyTorch MLP that uses the Amarel GPUs
during the scaled modeling stage. FRED-backed macro shocks are built from ALFRED
vintages when available, using the latest observation available at each vintage
date rather than later revised histories. The monthly panel carries both
one-month and three-month forward return horizons, plus CRSP-derived momentum,
turnover, and illiquidity controls when the needed fields are available. After
forming topic-managed long-short portfolios, the results stage runs a compact
latent factor diagnostic with PCA/SVD loadings and factor-score series.
The empirical diagnostics also include explicit timing-placebo tables that
contrast active exposures with lagged and one-month-ahead placebo exposures,
heterogeneity spreads across size and book-to-market subsamples, and
macro-conditioned topic spreads in months with mapped official release shocks.

The public figure pack is generated from scripts rather than notebooks. It covers
sample coverage, aggregate topic trends, topic-year and industry-topic heatmaps,
filing-embedding PCA, rolling rank IC, co-occurrence, event responses, latent
topic factors, the data-to-signal diagram, and model feature importance when the
LightGBM stage succeeds.
