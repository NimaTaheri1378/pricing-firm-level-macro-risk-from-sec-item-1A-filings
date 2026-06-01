# SEC Item 1A Macro Risk Pricing

This repository implements a point-in-time research pipeline for pricing firm-level macro
and operational risk exposures extracted from SEC Item 1A risk-factor disclosures.

The code is designed for a restricted-data workflow:

- public code and documentation;
- private WRDS/vendor extracts under ignored `data/`, `logs/`, and `artifacts/`;
- secrets only in ignored `.env` files or shell environment variables;
- resumable manifests for every slow pull or transformation.

## Quick Start

```bash
python -m pip install -e ".[ml,dev]"
sec-risk bootstrap
sec-risk smoke --run-id smoke_local
python scripts/build_public_demo.py
```

On Amarel, attach all work to the approved allocation:

```bash
srun --jobid=5752767 --overlap --pty bash -i
```

Then run:

```bash
sec-risk smoke --run-id smoke_$(date +%Y%m%d_%H%M%S)
sec-risk full --run-id full_$(date +%Y%m%d_%H%M%S)
```

## Data Access

The baseline project uses WRDS, SEC EDGAR, FRED/ALFRED, BLS, BEA, and EIA. Real API keys
and the SEC contact string must never be committed. Copy `.env.example` to `.env` locally
or on Amarel and fill values there.

The scaled run writes bounded macro pulls for FRED, ALFRED vintages, BLS, BEA, and
EIA plus a monthly macro-shock table under ignored `data/macro/` and
`manifests/macro/`. When ALFRED vintages are available, the shock builder uses
the latest observation available at each vintage date for FRED-backed series, so
event timing is based on real-time macro information rather than later revised
histories. SEC archive pulls are rate-limited and resumable by filing year.

## Modeling

The econometric stage produces Fama-MacBeth-style monthly coefficients, rank-IC
diagnostics, exposure decile spreads, event-month response tables, sparse daily
event-window response tables around large official macro shocks, timing-placebo
checks, size/book-to-market heterogeneity spreads, macro-conditioned spread
diagnostics, robustness slices, a CPU ElasticNet baseline, an optional LightGBM
challenger, and a CUDA PyTorch MLP when GPUs are visible. On a two-GPU Amarel
allocation the PyTorch model uses `DataParallel` and records the CUDA device
count in the ignored results manifest.

The scripted figure pack includes sample coverage, aggregate topic exposure,
topic-year and industry-topic heatmaps, filing-embedding PCA, rolling rank IC,
long-short return paths, topic co-occurrence, daily event response, latent topic
factor diagnostics, LightGBM feature importance when available, and a
data-to-signal pipeline diagram.

The verified full Amarel run completed the 2006-2025 pipeline with public-safe
documentation figures copied into `docs/figures/`. Private WRDS/vendor pulls,
run logs, manifests, and model artifacts remain ignored.

The monthly panel also carries filing-driven exposure changes, lagged Compustat
controls such as book-to-market, profitability, investment, and leverage using a
six-month accounting availability lag, and Fama-French factor data for excess
returns and factor-adjusted long-short alphas.

The primary text layer uses `sentence-transformers` when available: Item 1A
sentences are embedded on GPU, taxonomy seed phrases are embedded into the same
space, and filing-level topic exposures are scored from cosine similarity while
retaining seed-count columns for transparent robustness checks. The scaled run
also writes an ignored filing-embedding store under `data/features/`.

## Public-Safe Rule

Before any push, run:

```bash
sec-risk audit-public
```

The audit checks tracked files for high-risk secret patterns and confirms ignored private
folders are not staged.

## Repository Layout

- `src/sec_risk_pricing/`: pipeline package and CLI.
- `configs/`: sample windows, topic taxonomy, and runtime defaults.
- `scripts/`: Amarel entrypoints that attach to the approved allocation.
- `demo/` and `notebooks/public_demo.ipynb`: synthetic public demo assets.
- `docs/`: public-safe documentation pages.
- `tests/`: parser, topic, audit, and pipeline-helper smoke tests.

Private data, logs, manifests, and artifacts are created only in ignored folders.
The `demo/` folder contains a tiny fictional panel for exercising the public
demo figure path without WRDS or API credentials.
