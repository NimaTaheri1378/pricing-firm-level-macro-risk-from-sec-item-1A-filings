# Release Audit

This page records the public-safe release-prep evidence for the full
proposal-grade run. It contains only aggregate manifest summaries and tracked
artifact names; private logs, raw WRDS/vendor data, manifests, caches, and model
artifacts remain ignored.

## Evidence Snapshot

The June 1, 2026 Amarel run used the approved allocation and completed the full
2006-2025 pipeline.

| Area | Public-safe evidence |
| --- | --- |
| SEC Item 1A | 20 years, 397,121 Item 1A rows, zero missing unique accessions |
| WRDS backbone | 20 CRSP monthly years, 20 Compustat annual years, 92,711 CCM-link rows |
| Macro data | FRED, BLS, BEA, EIA, Fama-French factors, and macro shocks succeeded; ALFRED captured 293,273 vintage rows with partial status for unavailable vintages |
| Panels | 904,476 monthly rows and 30,837,656 daily event-window rows |
| Econometrics | 151 regression months, rank-IC, decile-spread, event-response, daily-event, placebo, heterogeneity, macro-conditioned, and robustness outputs |
| ML | ElasticNet, LightGBM, and CUDA MLP ran on 310,608 model rows; the CUDA MLP used two GPUs through `DataParallel` |
| Figures | 27 rendered figures passed nonempty checks; 14 public figures are tracked under `docs/figures/` |
| Safety | `.env`, logs, manifests, data, artifacts, caches, and model outputs are ignored; `sec-risk audit-public` must pass before any push |

## Visual QA

The tracked figure pack was reviewed after the final rerun. The data-to-signal
diagram uses horizontal non-crossing arrows, the LightGBM feature labels are
cleaned for readability, and the contact sheet shows no obvious overlapping
axis labels, legends, or annotations.

## Pre-Push Gate

Before publishing, rerun:

```bash
sec-risk audit-public
git status --short --ignored
git diff --check
```

Do not push if any private file is staged, if a literal credential appears in a
tracked file, or if a regenerated figure fails the nonempty or visual review
checks.
