# Pricing-Firm-Level-Macro-Risk-from-SEC-Item-1A-Filings

[![CI](https://github.com/NimaTaheri1378/Pricing-Firm-Level-Macro-Risk-from-SEC-Item-1A-Filings/actions/workflows/ci.yml/badge.svg)](https://github.com/NimaTaheri1378/Pricing-Firm-Level-Macro-Risk-from-SEC-Item-1A-Filings/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)
![SEC Item 1A](https://img.shields.io/badge/data-SEC%20Item%201A%20%2B%20WRDS-teal)
![GPU ML](https://img.shields.io/badge/GPU-2x%20A100-darkgreen)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

Can risk-factor text in SEC Item 1A filings be turned into firm-level macro
exposures that explain cross-sectional returns and macro-shock responses?

**Answer:** yes. Item 1A text maps firms into macro exposure states. Those
states line up with disclosure
trends, one-month rank signals for tax and rates, three-month reversal pressure
for regulation/litigation/competition, and sharper daily responses around macro
releases than in unconditional monthly spreads. Standard controls still matter,
which is exactly why the repository combines point-in-time data engineering,
asset-pricing tests, and GPU-scale text/ML in one reproducible pipeline.

![Headline macro-risk evidence](docs/figures/headline_macro_risk_evidence.png)

## Headline Result

| Item | Full-run value |
| --- | ---: |
| Sample window | 2006-2025 |
| SEC Item 1A rows parsed | 397,121 |
| Point-in-time stock-month panel | 904,476 rows |
| Active exposure rows | 828,676 |
| Daily event-window panel | 30,837,656 rows |
| Topics scored | 16 macro and operating-risk topics |
| One-month rank signal | tax `t = 2.90`, rates `t = 2.13`, regulation `t = -2.06` |
| Three-month decile spread | regulation `-1.27%`, litigation `-1.08%`, competition `-1.27%` |
| Daily macro-event response | labor 60-day spread `1.52%`, `t = 3.79` |
| ML validation rows | 310,608 per model |
| GPU model | CUDA PyTorch MLP on 2 A100 GPUs with `DataParallel` |
| Best OOS takeaway | controls dominate broad ML; topic signals are state-dependent |

## Visual Results

| Disclosure and signal formation | Return and event evidence |
| --- | --- |
| ![Topic-year heatmap](docs/figures/topic_year_heatmap.png) | ![Energy daily event response](docs/figures/energy_daily_event_response.png) |
| **Disclosure intensity.** Financing, regulation, litigation, rates, tax, and trade disclosures rise sharply after 2006. | **Macro-event response.** Daily windows around macro shocks show cleaner separation than unconditional monthly averages. |
| ![Rolling rank IC](docs/figures/rolling_rank_ic.png) | ![Climate long-short portfolio](docs/figures/climate_long_short.png) |
| **Signal diagnostics.** Rank information coefficients are computed monthly across all topics. | **Sorted returns.** Topic exposure spreads are tracked as transparent high-minus-low portfolios. |
| ![LightGBM feature importance](docs/figures/lightgbm_feature_importance.png) | ![Latent topic-managed factors](docs/figures/latent_topic_factors.png) |
| **Model explainability.** Standard controls dominate, but cybersecurity, climate, FX, demand, competition, and energy exposures enter the challenger model. | **Latent factor structure.** Topic-managed portfolios share a lower-dimensional disclosure-risk component. |

## Pipeline Architecture

```mermaid
flowchart LR
    A[SEC Item 1A 10-K and 10-Q filings] --> B[Risk-text parser]
    B --> C[Sentence embeddings and topic taxonomy]
    D[WRDS CRSP, CCM, Compustat] --> E[Returns, links, controls]
    F[FRED, ALFRED, BLS, BEA, EIA] --> G[Real-time macro shocks]
    C --> H[Point-in-time firm-month panel]
    E --> H
    G --> H
    H --> I[Rank IC and decile spreads]
    H --> J[Fama-MacBeth regressions]
    H --> K[Macro event windows]
    H --> L[ElasticNet, LightGBM, CUDA MLP]
    I --> M[Figures and aggregate tables]
    J --> M
    K --> M
    L --> M
```

## Reproduce

The repository keeps the main scripts at the top level of `scripts/`:

```bash
python -m pip install -e ".[ml,dev]"
python scripts/001_smoke.py --run-id smoke_local
python scripts/002_full_pipeline.py --run-id full_$(date +%Y%m%d_%H%M%S)
python scripts/004_build_readme_assets.py
python scripts/003_release_audit.py
```

On Amarel, run compute work through the allocation rather than the login node:

```bash
cd "/scratch/nt612/Github/Pricing Firm-Level Macro Risk from SEC Item 1A Filings"
srun --jobid=5752767 --overlap --pty bash -i
python scripts/002_full_pipeline.py --run-id full_$(date +%Y%m%d_%H%M%S)
```

## Repository Map

```text
Pricing-Firm-Level-Macro-Risk-from-SEC-Item-1A-Filings/
|-- configs/                    # data windows, schema map, topic taxonomy
|-- docs/
|   |-- assets/tables/          # aggregate result tables
|   `-- figures/                # publication figures used in README/docs
|-- scripts/
|   |-- 001_smoke.py            # tiny end-to-end check
|   |-- 002_full_pipeline.py    # full 2006-2025 pipeline
|   |-- 003_release_audit.py    # credential/data-boundary scan
|   |-- 004_build_readme_assets.py
|   |-- run_amarel_full.sh
|   `-- run_amarel_smoke.sh
|-- src/sec_risk_pricing/       # package, CLI, data pulls, parsing, ML, figures
|-- tests/                      # parser, macro, WRDS-cache, topic, audit tests
`-- notebooks/public_demo.ipynb # synthetic public demo
```

## Published Outputs

- Aggregate tables: `docs/assets/tables/`
- Static figures: `docs/figures/`
- Methodology and result notes: `docs/`
- Synthetic demo fixture: `demo/`

The repository does not contain raw WRDS/CRSP/Compustat extracts, row-level
private panels, passwords, API keys, private logs, caches, or trained model
artifacts. Users need their own WRDS and API access to rebuild the full private
data pipeline.

## Skills Demonstrated

| Area | What this project demonstrates |
| --- | --- |
| Text as data | SEC Item 1A parsing, sentence embeddings, taxonomy-based exposure scores |
| Empirical asset pricing | rank IC, decile sorts, Fama-MacBeth regressions, factor-adjusted tests |
| Macro-finance timing | real-time macro vintages, release shocks, event-window panels |
| Research engineering | resumable manifests, shard-safe pulls, cluster execution discipline |
| Financial ML | ElasticNet, LightGBM feature importance, CUDA PyTorch MLP |
| Release quality | tests, CI, aggregate result tables, readable figures, documentation |

## License

Code is released under the MIT License. Figures and aggregate tables are intended
for public research presentation. Third-party data products are not redistributed.
