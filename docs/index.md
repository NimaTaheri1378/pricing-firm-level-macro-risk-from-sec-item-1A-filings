# SEC Item 1A Macro Risk Pricing

This documentation site is generated from public-safe artifacts only. Raw WRDS/vendor
extracts, API logs, and private manifests remain outside git.

## Pipeline

1. Discover WRDS schemas and freeze a schema map.
2. Pull CRSP, Compustat, CCM, macro, and SEC filing metadata with manifests.
3. Parse Item 1A text and construct firm-topic exposure histories.
4. Build point-in-time monthly panels and sparse daily event-window panels.
5. Estimate econometric benchmarks, factor-adjusted tests, ML challengers, and
   publication figures.

The June 1, 2026 full Amarel run completed the 2006-2025 proposal pipeline and
produced a public-safe figure pack. See the completion matrix, results page, and
release audit for aggregate evidence and pre-push checks.

## Reproducibility

Every slow stage writes a manifest with row counts, source tables, outputs, and status.
Reruns should reuse successful shards and rebuild only missing or failed stages.
