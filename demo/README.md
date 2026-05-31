# Public Demo Fixtures

This folder contains tiny synthetic data for public demonstrations and CI-style
smoke checks. The rows are fictional and are not derived from WRDS, SEC filings,
vendor data, or private run outputs.

Run:

```bash
python scripts/build_public_demo.py
```

The script writes a public-safe demo figure to `docs/figures/` and a small
metrics file under ignored `artifacts/demo/`.
