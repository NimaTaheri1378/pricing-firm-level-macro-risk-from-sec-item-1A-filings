# Proposal Completion Matrix

This page is the public-safe evidence map for the full proposal-grade workflow.
It should be updated from manifests and release artifacts, not from raw restricted
data or private logs.

## Scope

The target is the complete SEC Item 1A macro-risk pricing pipeline for U.S.
common stocks over 2006-2025, including data pulls, Item 1A parsing, topic
exposures, point-in-time panels, econometrics, ML, figures, documentation, and
public-safety checks. A partial run or one completed stage is not completion.

## Evidence Checklist

The latest full-run evidence snapshot was regenerated on June 1, 2026 from the
approved Amarel allocation. The counts below are public-safe manifest summaries;
raw WRDS/vendor data, private logs, and model artifacts remain ignored.

| Requirement | Evidence source | Status |
| --- | --- | --- |
| Repository scaffold, package, CLI, configs, tests, docs | Tracked files under `src/`, `configs/`, `tests/`, `docs/` | Implemented |
| Secrets excluded from git | `.gitignore`, `.env.example`, `sec-risk audit-public`, `git status --ignored` | Verified clean before release prep |
| Amarel execution uses approved allocation only | Run logs and command lines using `srun --jobid=5752767 --overlap` | Verified for the full run |
| WRDS schema inventory frozen | `configs/schema_map.yml` plus schema manifest | Implemented |
| Small smoke checks for WRDS, SEC, macro APIs, parser, topics | Smoke run manifest and unit tests | Implemented |
| Full WRDS CRSP/Compustat/CCM pulls | WRDS manifests and cached Parquet row checks | Verified: 20 CRSP monthly years, 20 Compustat years, 117,830 CRSP-name rows, 92,711 CCM-link rows |
| SEC 10-K/10-Q metadata, 2006-2025 | `manifests/sec/submissions_metadata.json` | Verified |
| SEC Item 1A archive extraction, all years | `manifests/sec/item1a/<year>.json` for every year | Verified: 20 years, 397,121 Item 1A rows, zero missing unique accessions |
| Embedding-based topic exposure matrix | `manifests/features/topic_scores/<year>.json`, `data/features/filing_embeddings/` | Verified: 20 topic-score years plus filing-embedding PCA sample |
| Macro series and shocks from FRED/ALFRED/BLS/BEA/EIA | `manifests/macro/*.json`, including `alfred_observations.json` | Verified: FRED, BLS, BEA, EIA, and macro-shock tables succeeded; ALFRED has a partial manifest for unavailable vintages but 293,273 vintage rows were captured |
| Benchmark Fama-French factors | `manifests/factors/french_factors_monthly.json`, panel `factor_columns` | Verified: 240 monthly factor rows |
| Point-in-time monthly panel | `manifests/panel/monthly_panel.json` | Verified: 904,476 panel rows |
| Sparse daily CRSP event-window panel | `manifests/wrds/crsp_daily_events.json`, `manifests/panel/daily_event_panel.json` | Verified: 30,837,656 event-window rows |
| Lagged Compustat controls, CRSP controls, exposure changes, and 1M/3M horizons | Panel manifest fields `accounting_controls`, `exposure_change_columns`, and `return_horizons` | Verified in the panel build |
| Sample and topic-validation tables | `artifacts/tables/sample_counts_by_year.csv`, `topic_validation_summary.csv`, `topic_exposure_by_year.csv` | Verified from ignored tables |
| Econometric tables and exposure-sorted figures | `manifests/results/econometrics_figures.json`, `artifacts/tables/`, `docs/figures/` | Verified: 151 regression months and 14 public figures |
| Factor-adjusted portfolio alphas | `artifacts/tables/<topic>_factor_adjusted_long_short.csv` | Verified |
| Topic-managed latent factor diagnostics | `artifacts/tables/topic_managed_*`, `topic_factor_pca_*`, `docs/figures/latent_topic_factors.png` | Verified |
| Embedding PCA and topic heatmap visuals | `artifacts/tables/filing_embedding_pca_sample.csv`, `docs/figures/filing_embedding_pca.png`, `docs/figures/topic_year_heatmap.png` | Verified |
| Proposal-grade figure pack | sample coverage, industry-topic heatmap, rolling IC, co-occurrence network, data-to-signal diagram, and LightGBM importance figures | Verified and visually reviewed |
| Rank-IC, decile spread, event-response, timing-placebo, heterogeneity, macro-conditioned, and robustness tables | `artifacts/tables/rank_ic_*`, `topic_decile_*`, `event_month_*`, `daily_event_*`, `placebo_timing_*`, `heterogeneity_topic_*`, `macro_conditioned_topic_*`, `robustness_summary.csv` | Verified: 2,560 rank-IC rows, 2,560 decile-spread rows, 1,485 event-response rows, 3,832 placebo rows, 5,008 heterogeneity rows, 151 macro-conditioned rows |
| Predictive ML models | ElasticNet, LightGBM feature importance, and CUDA MLP metrics in results manifest | Verified: 310,608 rows per ML model |
| GPU ML model run | Results manifest fields for CUDA device count and model artifact under ignored `artifacts/` | Verified: 2 CUDA devices and PyTorch `DataParallel` |
| Figure rendering and manual visual review | `manifests/results/figure_quality.json`, nonempty files in `docs/figures/`, and visual QA notes | Verified: 27 nonempty rendered figures; 14 public figures reviewed |
| Public-safe documentation and release notes | `README.md`, `docs/`, release checklist | Implemented for release prep |
| Final secret scan and public-safety audit | `sec-risk audit-public`, exact-key scan, `git status --ignored` | Verified locally and on Amarel before commit |

## Completion Rule

The tracked repository is ready for public-safe release preparation only when
the audit commands still pass on the final commit. Raw WRDS/vendor extracts,
private manifests, logs, and model artifacts remain ignored and must not be
committed.
