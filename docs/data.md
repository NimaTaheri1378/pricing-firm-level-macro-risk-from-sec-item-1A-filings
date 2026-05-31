# Data

This project is built around public code and private restricted-data extracts.

## Sources

- SEC EDGAR submissions and filing archives for 10-K and 10-Q risk-factor text.
- WRDS CRSP monthly returns, delisting returns, prices, shares, and identifiers.
- WRDS CRSP daily returns for sparse event windows around large macro shocks.
- WRDS Compustat fundamentals and CRSP/Compustat Merged link tables.
- FRED/ALFRED, BLS, BEA, and EIA for macro states and release-linked series.
- Kenneth French factor files for excess-return and factor-adjusted tests.

## Timing Discipline

SEC text exposures become active only after the SEC acceptance date when available.
Compustat controls enter with an accounting availability lag and are mapped through
valid CCM link dates. Daily event panels use only event-window CRSP rows and the
latest disclosure exposure available before the macro-shock date.

Every restricted extract writes a manifest with row counts and status. SEC Item 1A
manifests also compare output accessions to metadata accessions so unavailable
archive documents are visible as fetch-error rows rather than silently omitted.

## Private Files

Raw extracts, API logs, manifests, model caches, and `.env` files are ignored by git.
Only synthetic fixtures and public-safe documentation should be committed.
