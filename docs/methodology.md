# Methodology

The pipeline constructs a point-in-time firm-topic exposure matrix from SEC Item 1A
risk-factor disclosures. Each exposure becomes active only after the SEC acceptance
date when available, with filing date as the fallback, and is merged into CRSP
monthly observations through Compustat and CCM identifiers.

The first implementation uses a transparent seed-taxonomy scorer. Embedding-based
extensions are isolated behind the same topic-score interface so they can be added
without changing downstream panel or econometric code.

Baseline tests include cross-sectional return regressions, exposure-sorted returns,
sparse predictive models with temporal train/test discipline, and a CUDA-backed
PyTorch MLP that uses the Amarel GPUs during the scaled modeling stage.
