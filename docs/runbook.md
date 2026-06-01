# Runbook

This runbook is public-safe. It describes commands and checks without including
credentials, private paths beyond the approved project workspace, or restricted data.

## Amarel Execution

Use the approved allocation and scratch project directory only:

```bash
cd "/scratch/nt612/Github/Pricing Firm-Level Macro Risk from SEC Item 1A Filings"
srun --jobid=5752767 --overlap --pty bash -i
```

Keep login-node activity lightweight. Use the login node only for `ssh`, `sftp`,
`squeue`, and launching or attaching to `srun` work. Python, pandas, pytest,
public-audit scans, manifest parsing, model fitting, figure rendering, and any
other CPU- or memory-heavy command should run inside the allocation through
`srun --jobid=5752767 --overlap`.

Smoke check:

```bash
./scripts/run_amarel_smoke.sh smoke_$(date +%Y%m%d_%H%M%S)
```

Full run:

```bash
nohup srun --jobid=5752767 --overlap --nodes=1 --ntasks=1 --cpus-per-task=32 --mem=180G \
  bash -lc './scripts/run_amarel_full.sh full_$(date +%Y%m%d_%H%M%S)' \
  > logs/runs/full_driver.out 2> logs/runs/full_driver.err &
```

## Monitoring

```bash
squeue -j 5752767
tail -n 80 logs/runs/<run_id>/full.log
cat manifests/sec/submissions_metadata.progress.json
find manifests -type f | sort
```

If deeper inspection is needed, attach to the allocation first and run the probe
from the compute node:

```bash
srun --jobid=5752767 --overlap bash -lc 'python -m sec_risk_pricing.cli audit-public'
```

For the SEC archive stage, final yearly manifests are authoritative. Stale
`*.progress.json` files can remain after a final `<year>.json` is written. Check
that each final manifest reports zero `missing_unique_accessions`; any
`fetch_error_count` should be summarized before empirical interpretation.

For downstream stages, verify the feature, panel, factor, result, and figure
manifests before reading tables. If a run is interrupted, keep completed shards
and rebuild only missing or failed shards.

## Public Release Checklist

Before any push:

```bash
sec-risk audit-public
git status --short --ignored
```

Confirm that `.env`, logs, manifests, raw data, private artifacts, and caches are ignored.
Do not commit or publish raw WRDS/vendor extracts.

## Public Demo

The public demo uses fictional rows only:

```bash
python scripts/build_public_demo.py
```

It writes `docs/figures/public_demo_synthetic_topic_spread.png` and an ignored
metrics file under `artifacts/demo/`. Do not replace the demo fixture with WRDS
or SEC-derived rows.
