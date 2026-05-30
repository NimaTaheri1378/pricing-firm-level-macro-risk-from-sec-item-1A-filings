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
- `docs/`: public-safe documentation pages.
- `tests/`: parser, topic, and audit smoke tests.

Private data, logs, manifests, and artifacts are created only in ignored folders.
