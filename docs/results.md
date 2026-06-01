# Results

This page is intentionally public-safe. It should be updated only with figures,
tables, and claims that pass the restricted-data audit.

## Verified Full-Run Outputs

The June 1, 2026 full Amarel run completed the 2006-2025 pipeline and produced
the public-safe figure pack in `docs/figures/`. The evidence below reports
manifest-level counts only; it is not a substitute for a manuscript results
section and does not reveal raw restricted rows.

- SEC Item 1A extraction: 20 filing years, 397,121 Item 1A rows, zero missing
  unique accessions.
- Data backbone: 20 CRSP monthly years, 20 Compustat annual years, 92,711 CCM
  link rows, 117,830 CRSP-name rows, and 37,440 Compustat-company CIK rows.
- Macro data: FRED, BLS, BEA, EIA, Fama-French factors, and macro-shock tables
  completed; ALFRED completed with a partial-status vintage manifest where some
  vintages were unavailable.
- Panels: 904,476 point-in-time monthly rows and 30,837,656 sparse daily
  event-window rows.
- Econometrics: 151 regression months, 2,560 rank-IC rows, 2,560 one-month
  decile-spread rows, 640 three-month rank-IC rows, 640 three-month
  decile-spread rows, 1,485 event-month response rows, and 709 daily event-study
  rows.
- Additional empirical diagnostics: 3,832 timing-placebo rows, 5,008
  heterogeneity rows, and 151 macro-conditioned spread rows.
- ML: ElasticNet, LightGBM, and CUDA PyTorch MLP each ran on 310,608 model rows;
  the PyTorch MLP detected two CUDA devices and used `DataParallel`.
- Figure QA: 27 rendered figures passed nonempty checks; 14 public figures were
  copied into `docs/figures/` and visually reviewed for readable labels,
  non-overlapping annotations, and a clean data-to-signal arrow layout.

## Public Figures

The tracked public figure pack contains:

- `aggregate_topic_exposures.png`
- `climate_decile_spread.png`
- `climate_long_short.png`
- `climate_ret3m_decile_spread.png`
- `data_to_signal_pipeline.png`
- `energy_daily_event_response.png`
- `filing_embedding_pca.png`
- `latent_topic_factors.png`
- `lightgbm_feature_importance.png`
- `public_demo_synthetic_topic_spread.png`
- `rolling_rank_ic.png`
- `sample_coverage_by_year.png`
- `topic_cooccurrence_network.png`
- `topic_year_heatmap.png`

## Claim Discipline

These outputs show that the proposal-grade pipeline has run end to end. Economic
claims should still be written from the final tables and the manuscript claim
ledger, with every claim tied to a specific regenerated table or figure. Raw
WRDS/vendor extracts, private manifests, logs, and trained model artifacts remain
outside git.
