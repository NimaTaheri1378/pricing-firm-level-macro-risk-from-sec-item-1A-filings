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

| Requirement | Evidence source | Status |
| --- | --- | --- |
| Repository scaffold, package, CLI, configs, tests, docs | Tracked files under `src/`, `configs/`, `tests/`, `docs/` | Implemented |
| Secrets excluded from git | `.gitignore`, `.env.example`, `sec-risk audit-public`, `git status --ignored` | Implemented; re-run before release |
| Amarel execution uses approved allocation only | Run logs and command lines using `srun --jobid=5752767 --overlap` | Running |
| WRDS schema inventory frozen | `configs/schema_map.yml` plus schema manifest | Implemented |
| Small smoke checks for WRDS, SEC, macro APIs, parser, topics | Smoke run manifest and unit tests | Implemented |
| Full WRDS CRSP/Compustat/CCM pulls | WRDS manifests and cached Parquet row checks | Implemented for current full run inputs |
| SEC 10-K/10-Q metadata, 2006-2025 | `manifests/sec/submissions_metadata.json` | Implemented |
| SEC Item 1A archive extraction, all years | `manifests/sec/item1a/<year>.json` for every year | Running |
| Embedding-based topic exposure matrix | `manifests/features/topic_scores/<year>.json`, `data/features/filing_embeddings/` | Pending full Item 1A completion |
| Macro series and shocks from FRED/ALFRED/BLS/BEA/EIA | `manifests/macro/*.json`, including `alfred_observations.json` | Implemented; verify ALFRED manifest after full run |
| Benchmark Fama-French factors | `manifests/factors/french_factors_monthly.json`, panel `factor_columns` | Pending full run factor pull |
| Point-in-time monthly panel | `manifests/panel/monthly_panel.json` | Pending topic exposures |
| Sparse daily CRSP event-window panel | `manifests/wrds/crsp_daily_events.json`, `manifests/panel/daily_event_panel.json` | Pending macro shocks and topic exposures |
| Lagged Compustat controls, CRSP controls, exposure changes, and 1M/3M horizons | Panel manifest fields `accounting_controls`, `exposure_change_columns`, and `return_horizons` | Pending panel |
| Sample and topic-validation tables | `artifacts/tables/sample_counts_by_year.csv`, `topic_validation_summary.csv`, `topic_exposure_by_year.csv` | Pending panel |
| Econometric tables and exposure-sorted figures | `manifests/results/econometrics_figures.json`, `artifacts/tables/`, `docs/figures/` | Pending panel |
| Factor-adjusted portfolio alphas | `artifacts/tables/<topic>_factor_adjusted_long_short.csv` | Pending panel |
| Topic-managed latent factor diagnostics | `artifacts/tables/topic_managed_*`, `topic_factor_pca_*`, `docs/figures/latent_topic_factors.png` | Pending panel |
| Embedding PCA and topic heatmap visuals | `artifacts/tables/filing_embedding_pca_sample.csv`, `docs/figures/filing_embedding_pca.png`, `docs/figures/topic_year_heatmap.png` | Pending panel |
| Proposal-grade figure pack | sample coverage, industry-topic heatmap, rolling IC, co-occurrence network, data-to-signal diagram, and LightGBM importance figures | Pending panel/results |
| Rank-IC, decile spread, event-response, timing-placebo, heterogeneity, macro-conditioned, and robustness tables | `artifacts/tables/rank_ic_*`, `topic_decile_*`, `event_month_*`, `daily_event_*`, `placebo_timing_*`, `heterogeneity_topic_*`, `macro_conditioned_topic_*`, `robustness_summary.csv` | Pending panel |
| Predictive ML models | ElasticNet, optional LightGBM feature importance, and CUDA MLP metrics in results manifest | Pending panel |
| GPU ML model run | Results manifest fields for CUDA device count and model artifact under ignored `artifacts/` | Pending panel |
| Figure rendering and manual visual review | `manifests/results/figure_quality.json`, nonempty files in `docs/figures/`, and visual QA notes | Pending final outputs |
| Public-safe documentation and release notes | `README.md`, `docs/`, release checklist | In progress |
| Final secret scan and public-safety audit | `sec-risk audit-public`, exact-key scan, `git status --ignored` | Pending final release |

## Completion Rule

The project is not complete until every pending row above is supported by a
successful manifest, verified artifact, or explicit documented blocker. Raw
WRDS/vendor extracts, private manifests, logs, and model artifacts remain ignored
and must not be committed.
