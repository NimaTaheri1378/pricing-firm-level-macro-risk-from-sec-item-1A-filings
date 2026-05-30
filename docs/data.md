# Data

This project is built around public code and private restricted-data extracts.

## Sources

- SEC EDGAR submissions and filing archives for 10-K and 10-Q risk-factor text.
- WRDS CRSP monthly returns, delisting returns, prices, shares, and identifiers.
- WRDS Compustat fundamentals and CRSP/Compustat Merged link tables.
- FRED/ALFRED, BLS, BEA, and EIA for macro states and release-linked series.

## Private Files

Raw extracts, API logs, manifests, model caches, and `.env` files are ignored by git.
Only synthetic fixtures and public-safe documentation should be committed.
