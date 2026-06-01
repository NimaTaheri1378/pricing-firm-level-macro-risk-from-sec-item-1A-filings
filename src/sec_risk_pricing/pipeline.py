from __future__ import annotations

import os
import subprocess
import textwrap
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import requests
import yaml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import __version__
from .audit import scan_tracked_files
from .config import load_settings, secret_status
from .factor_data import fetch_french_factors
from .figures import topic_bar
from .log import setup_logging
from .macro_data import (
    api_smoke,
    build_macro_shocks,
    fetch_alfred_series_vintages,
    fetch_bea_nipa_gdp,
    fetch_bls_series,
    fetch_eia_retail_energy_price,
    fetch_fred_series,
)
from .manifest import read_json, write_manifest
from .paths import ensure_project_dirs, run_dir
from .sec_edgar import (
    all_submission_rows,
    extract_item_1a,
    fetch_archive_document,
    fetch_submissions,
    html_to_text,
    latest_item_1a,
    recent_filings_table,
    sec_smoke,
)
from .topics import (
    representative_sentences,
    score_topics,
    score_topics_from_embeddings,
    split_sentences,
    topic_seed_texts,
)
from .wrds_access import connect_wrds, discover_schema, raw_sql_to_parquet, smoke_wrds


_TOPIC_WORKER_TAXONOMY: dict[str, Any] | None = None

TOPIC_NAMES = {
    "inflation",
    "rates",
    "labor",
    "supply_chain",
    "energy",
    "regulation",
    "cybersecurity",
    "financing",
    "fx",
    "climate",
    "demand",
    "competition",
    "technology",
    "litigation",
    "tax",
    "trade",
}


def _pretty_label(value: Any) -> str:
    raw = str(value).strip()
    if raw.startswith("d_") and len(raw) > 2:
        return f"Delta {_pretty_label(raw[2:])}"
    text = raw.replace("_", " ")
    replacements = {
        "fx": "FX",
        "sic": "SIC",
        "crsp": "CRSP",
        "wrds": "WRDS",
        "sec": "SEC",
        "gpu": "GPU",
        "ml": "ML",
    }
    words = [replacements.get(word.lower(), word.title()) for word in text.split()]
    return " ".join(words)


def _wrapped_label(value: Any, width: int = 14) -> str:
    label = _pretty_label(value)
    return "\n".join(textwrap.wrap(label, width=width, break_long_words=False)) or label


def _save_png_copies(fig: Any, destinations: list[Path]) -> None:
    for dest in destinations:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=180, bbox_inches="tight", facecolor="white")


def bootstrap() -> None:
    root = load_settings().root
    ensure_project_dirs(root)
    for path in [root / "tests", root / "scripts", root / "docs" / "figures"]:
        path.mkdir(parents=True, exist_ok=True)


def _schema_paths(root: Path) -> tuple[Path, Path]:
    return root / "configs" / "schema_map.yml", root / "manifests" / "schema_inventory.json"


def _load_schema(root: Path) -> dict[str, Any]:
    path = root / "configs" / "schema_map.yml"
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _split_table(name: str | None) -> tuple[str, str] | tuple[None, None]:
    if not name or "." not in name:
        return None, None
    lib, table = name.split(".", 1)
    return lib, table


def _available_columns(schema: dict[str, Any], label: str) -> list[str]:
    return [str(col).lower() for col in schema.get("column_samples", {}).get(label, [])]


def _select_columns(available: list[str], desired: list[str]) -> list[str]:
    return [col for col in desired if col.lower() in available]


def _parquet_tree(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return sorted(
        file
        for file in path.rglob("*.parquet")
        if ".partial" not in file.name and ".tmp" not in file.name
    )


def _read_parquet_tree(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    files = _parquet_tree(path)
    if not files:
        return pd.DataFrame()
    frames = [frame for file in files if not (frame := pd.read_parquet(file, columns=columns)).empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _to_naive_date(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
    return parsed.dt.tz_convert(None).dt.normalize()


def _effective_date_from_record(record: dict[str, Any]) -> str | None:
    accepted_at = pd.to_datetime(record.get("acceptance_datetime"), errors="coerce", utc=True)
    if pd.notna(accepted_at):
        return accepted_at.tz_convert(None).normalize().date().isoformat()
    filing_date = pd.to_datetime(record.get("filing_date"), errors="coerce")
    if pd.notna(filing_date):
        return filing_date.date().isoformat()
    return None


def _topic_worker_init(taxonomy: dict[str, Any]) -> None:
    global _TOPIC_WORKER_TAXONOMY
    _TOPIC_WORKER_TAXONOMY = taxonomy


def _score_topic_record(record: dict[str, Any], taxonomy: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    scores = score_topics(
        record.get("item_1a_text") or "",
        taxonomy or _TOPIC_WORKER_TAXONOMY or {},
    )
    if scores.empty:
        return []
    scores["cik"] = str(record.get("cik", "")).zfill(10)
    scores["accession"] = record.get("accession")
    scores["form"] = record.get("form")
    scores["filing_date"] = record.get("filing_date")
    scores["acceptance_datetime"] = record.get("acceptance_datetime")
    scores["effective_date"] = _effective_date_from_record(record)
    scores["item_1a_chars"] = record.get("item_1a_chars")
    return scores.to_dict("records")


def smoke(run_id: str) -> dict[str, Any]:
    settings = load_settings()
    dirs = ensure_project_dirs(settings.root)
    rdir = run_dir(run_id, settings.root)
    logger = setup_logging(rdir / "smoke.log")
    logger.info("smoke_start version=%s run_id=%s", __version__, run_id)
    logger.info("secret_status=%s", secret_status())

    results: dict[str, Any] = {"run_id": run_id}

    results["wrds"] = smoke_wrds(rdir / "wrds_smoke.json")
    schema_path, schema_manifest = _schema_paths(settings.root)
    results["schema"] = discover_schema(schema_path, schema_manifest)
    results["macro"] = api_smoke(rdir / "macro_api_smoke.json")
    results["sec"] = sec_smoke(rdir / "sec_smoke.json")

    item_1a = latest_item_1a()
    topic_scores = score_topics(item_1a, settings.taxonomy)
    topic_path = rdir / "topic_smoke.parquet"
    topic_scores.to_parquet(topic_path, index=False)
    figure_path = dirs["figures"] / f"{run_id}_topic_smoke.png"
    topic_bar(topic_scores, figure_path)
    write_manifest(
        rdir / "topic_smoke.json",
        "success",
        item_1a_chars=len(item_1a),
        topic_rows=int(len(topic_scores)),
        output=str(topic_path),
        figure=str(figure_path),
    )
    results["topic_smoke"] = {"rows": int(len(topic_scores)), "figure": str(figure_path)}

    # Tiny WRDS data check: one narrow CRSP-like query if schema discovery found a table.
    try:
        schema = _load_schema(settings.root)
        table_name = schema.get("selected", {}).get("crsp_monthly")
        columns = _available_columns(schema, "crsp_monthly")
        if table_name and columns:
            lib, table = _split_table(table_name)
            date_col = "date" if "date" in columns else columns[0]
            selected_cols = _select_columns(
                columns, ["permno", "permco", date_col, "ret", "retx", "dlret", "prc", "shrout"]
            )
            query = (
                f"select {', '.join(selected_cols)} from {lib}.{table} "
                f"where {date_col} between '2020-01-01' and '2020-01-31' limit 1000"
            )
            db = connect_wrds()
            try:
                rows = raw_sql_to_parquet(
                    db,
                    query,
                    rdir / "crsp_monthly_tiny.parquet",
                    rdir / "crsp_monthly_tiny.json",
                )
            finally:
                db.close()
            results["crsp_tiny_rows"] = rows
    except Exception as exc:
        logger.warning("crsp_tiny_failed type=%s", type(exc).__name__)
        results["crsp_tiny_error"] = type(exc).__name__

    write_manifest(rdir / "smoke_manifest.json", "success", **results)
    logger.info("smoke_complete run_id=%s", run_id)
    return results


def _yearly_wrds_pull(
    *,
    root: Path,
    schema: dict[str, Any],
    label: str,
    date_col: str,
    desired_cols: list[str],
    start_year: int,
    end_year: int,
) -> dict[str, int]:
    selected = schema.get("selected", {}).get(label)
    lib, table = _split_table(selected)
    if not lib or not table:
        return {}
    available = _available_columns(schema, label)
    cols = _select_columns(available, desired_cols)
    if date_col not in cols and date_col in available:
        cols.append(date_col)
    if not cols:
        return {}

    db = connect_wrds()
    rows_by_year: dict[str, int] = {}
    try:
        for year in range(start_year, end_year + 1):
            out = root / "data" / "wrds" / label / f"year={year}" / "part.parquet"
            manifest = root / "manifests" / "wrds" / label / f"{year}.json"
            existing = read_json(manifest)
            if existing.get("status") == "success" and out.exists():
                rows_by_year[str(year)] = int(existing.get("rows", 0))
                continue
            query = (
                f"select {', '.join(cols)} from {lib}.{table} "
                f"where {date_col} between '{year}-01-01' and '{year}-12-31'"
            )
            rows_by_year[str(year)] = raw_sql_to_parquet(db, query, out, manifest)
    finally:
        db.close()
    return rows_by_year


def _collapse_date_ranges(ranges: list[tuple[pd.Timestamp, pd.Timestamp]]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if not ranges:
        return []
    ordered = sorted((pd.Timestamp(start), pd.Timestamp(end)) for start, end in ranges)
    collapsed: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for start, end in ordered:
        if not collapsed or start > collapsed[-1][1] + pd.Timedelta(days=1):
            collapsed.append((start, end))
            continue
        prev_start, prev_end = collapsed[-1]
        collapsed[-1] = (prev_start, max(prev_end, end))
    return collapsed


def _single_wrds_table_pull(
    *,
    root: Path,
    schema: dict[str, Any],
    label: str,
    desired_cols: list[str],
) -> int:
    selected = schema.get("selected", {}).get(label)
    lib, table = _split_table(selected)
    if not lib or not table:
        return 0
    available = _available_columns(schema, label)
    cols = _select_columns(available, desired_cols)
    if not cols:
        return 0
    out = root / "data" / "wrds" / label / "part.parquet"
    manifest = root / "manifests" / "wrds" / f"{label}.json"
    existing = read_json(manifest)
    if existing.get("status") == "success" and out.exists():
        return int(existing.get("rows", 0))
    query = f"select {', '.join(cols)} from {lib}.{table}"
    db = connect_wrds()
    try:
        return raw_sql_to_parquet(db, query, out, manifest)
    finally:
        db.close()


def _comp_company_universe(root: Path, schema: dict[str, Any]) -> pd.DataFrame:
    out = root / "data" / "wrds" / "comp_company_cik.parquet"
    manifest = root / "manifests" / "wrds" / "comp_company_cik.json"
    existing = read_json(manifest)
    if existing.get("status") == "success" and out.exists():
        return pd.read_parquet(out)

    selected = schema.get("selected", {}).get("comp_company")
    lib, table = _split_table(selected)
    if not lib or not table:
        return pd.DataFrame({"cik": ["0000320193", "0000789019"]})
    available = _available_columns(schema, "comp_company")
    cols = _select_columns(available, ["gvkey", "cik", "conm", "sic", "naics"])
    if "cik" not in cols:
        return pd.DataFrame({"cik": ["0000320193", "0000789019"]})
    query = f"select {', '.join(cols)} from {lib}.{table} where cik is not null"
    db = connect_wrds()
    try:
        frame = db.raw_sql(query)
    finally:
        db.close()
    frame["cik"] = frame["cik"].astype(str).str.extract(r"(\d+)")[0].str.zfill(10)
    frame = frame.dropna(subset=["cik"]).drop_duplicates("cik")
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    write_manifest(
        manifest,
        "success",
        rows=int(len(frame)),
        output=str(out),
        source=selected,
    )
    return frame


def _linked_cik_universe(root: Path) -> list[str]:
    crsp = _read_parquet_tree(root / "data" / "wrds" / "crsp_monthly", columns=["permno"])
    ccm = _read_parquet_tree(root / "data" / "wrds" / "ccm_link")
    company_path = root / "data" / "wrds" / "comp_company_cik.parquet"
    if crsp.empty or ccm.empty or not company_path.exists():
        return []
    company = pd.read_parquet(company_path)
    crsp.columns = [col.lower() for col in crsp.columns]
    ccm.columns = [col.lower() for col in ccm.columns]
    company.columns = [col.lower() for col in company.columns]
    if "permno" not in crsp.columns or "lpermno" not in ccm.columns:
        return []
    if not {"gvkey", "cik"}.issubset(company.columns):
        return []
    permnos = set(pd.to_numeric(crsp["permno"], errors="coerce").dropna().astype(int).unique())
    ccm["lpermno"] = pd.to_numeric(ccm["lpermno"], errors="coerce")
    ccm = ccm[ccm["lpermno"].isin(permnos)]
    if "linktype" in ccm.columns:
        ccm = ccm[ccm["linktype"].isin(["LU", "LC", "LS"])]
    if "linkprim" in ccm.columns:
        ccm = ccm[ccm["linkprim"].isin(["P", "C"])]
    gvkeys = set(ccm["gvkey"].dropna().astype(str).unique())
    company = company[company["gvkey"].astype(str).isin(gvkeys)].copy()
    company["cik"] = company["cik"].astype(str).str.extract(r"(\d+)")[0].str.zfill(10)
    return sorted(company["cik"].dropna().drop_duplicates().tolist())


def _first_existing_numeric(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    values = pd.Series(np.nan, index=frame.index, dtype="float64")
    for column in columns:
        if column in frame.columns:
            values = values.fillna(pd.to_numeric(frame[column], errors="coerce"))
    return values


def _build_accounting_controls(root: Path) -> pd.DataFrame:
    funda = _read_parquet_tree(root / "data" / "wrds" / "comp_funda")
    ccm = _read_parquet_tree(root / "data" / "wrds" / "ccm_link")
    if funda.empty or ccm.empty:
        return pd.DataFrame()
    funda.columns = [col.lower() for col in funda.columns]
    ccm.columns = [col.lower() for col in ccm.columns]
    if not {"gvkey", "datadate"}.issubset(funda.columns) or not {"gvkey", "lpermno"}.issubset(
        ccm.columns
    ):
        return pd.DataFrame()

    funda = funda.copy()
    funda["gvkey"] = funda["gvkey"].astype(str)
    funda["datadate"] = pd.to_datetime(funda["datadate"], errors="coerce")
    funda = funda.dropna(subset=["gvkey", "datadate"]).sort_values(["gvkey", "datadate"])

    assets = _first_existing_numeric(funda, ["at"])
    liabilities = _first_existing_numeric(funda, ["lt"])
    seq = _first_existing_numeric(funda, ["seq"])
    ceq = _first_existing_numeric(funda, ["ceq"])
    preferred = _first_existing_numeric(funda, ["pstkrv", "pstkl", "pstk"]).fillna(0)
    deferred_tax = _first_existing_numeric(funda, ["txditc"]).fillna(0)
    book_equity = seq.fillna(ceq + preferred).fillna(assets - liabilities) + deferred_tax - preferred

    income = _first_existing_numeric(funda, ["ib", "oancf"])
    debt = _first_existing_numeric(funda, ["dltt"]).fillna(0) + _first_existing_numeric(funda, ["dlc"]).fillna(0)
    controls = pd.DataFrame(
        {
            "gvkey": funda["gvkey"],
            "datadate": funda["datadate"],
            "available_date": funda["datadate"] + pd.DateOffset(months=6),
            "book_equity": book_equity.where(book_equity > 0),
            "assets": assets.where(assets > 0),
            "profitability": income / book_equity.where(book_equity > 0),
            "leverage": debt / assets.where(assets > 0),
            "sic": funda["sic"] if "sic" in funda.columns else pd.NA,
        }
    )
    controls["investment"] = controls.groupby("gvkey")["assets"].pct_change()
    controls = controls.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["gvkey", "available_date"]
    )

    ccm = ccm.rename(columns={"lpermno": "permno"}).copy()
    ccm["gvkey"] = ccm["gvkey"].astype(str)
    ccm["permno"] = pd.to_numeric(ccm["permno"], errors="coerce")
    if "linkdt" in ccm.columns:
        ccm["linkdt"] = pd.to_datetime(ccm["linkdt"], errors="coerce").fillna(
            pd.Timestamp("1900-01-01")
        )
    else:
        ccm["linkdt"] = pd.Timestamp("1900-01-01")
    if "linkenddt" in ccm.columns:
        ccm["linkenddt"] = pd.to_datetime(ccm["linkenddt"], errors="coerce").fillna(
            pd.Timestamp("2100-01-01")
        )
    else:
        ccm["linkenddt"] = pd.Timestamp("2100-01-01")
    if "linktype" in ccm.columns:
        ccm = ccm[ccm["linktype"].isin(["LU", "LC", "LS"])]
    if "linkprim" in ccm.columns:
        ccm = ccm[ccm["linkprim"].isin(["P", "C"])]
    linked = controls.merge(ccm, on="gvkey", how="inner")
    linked = linked[
        (linked["available_date"] >= linked["linkdt"])
        & (linked["available_date"] <= linked["linkenddt"])
    ].dropna(subset=["permno"])
    linked["permno"] = linked["permno"].astype(int)
    keep = [
        "permno",
        "available_date",
        "gvkey",
        "book_equity",
        "assets",
        "profitability",
        "investment",
        "leverage",
        "sic",
    ]
    return (
        linked[keep]
        .sort_values(["permno", "available_date"])
        .drop_duplicates(["permno", "available_date"], keep="last")
    )


def _read_monthly_factors(root: Path) -> pd.DataFrame:
    path = root / "data" / "factors" / "french_factors_monthly.parquet"
    if not path.exists():
        return pd.DataFrame()
    factors = pd.read_parquet(path)
    if factors.empty or "date" not in factors.columns:
        return pd.DataFrame()
    factors = factors.copy()
    factors["date"] = pd.to_datetime(factors["date"], errors="coerce") + pd.offsets.MonthEnd(0)
    for col in factors.columns:
        if col != "date":
            factors[col] = pd.to_numeric(factors[col], errors="coerce")
    return factors.dropna(subset=["date"]).sort_values("date")


def _apply_crsp_names_filter(crsp: pd.DataFrame, names: pd.DataFrame) -> pd.DataFrame:
    if crsp.empty or names.empty:
        return crsp
    names = names.copy()
    names.columns = [col.lower() for col in names.columns]
    required = {"permno", "namedt", "nameendt", "shrcd", "exchcd"}
    if not required.issubset(names.columns):
        return crsp
    names["permno"] = pd.to_numeric(names["permno"], errors="coerce")
    names["namedt"] = pd.to_datetime(names["namedt"], errors="coerce")
    names["nameendt"] = pd.to_datetime(names["nameendt"], errors="coerce").fillna(
        pd.Timestamp("2100-01-01")
    )
    names["shrcd"] = pd.to_numeric(names["shrcd"], errors="coerce")
    names["exchcd"] = pd.to_numeric(names["exchcd"], errors="coerce")
    names = names.dropna(subset=["permno", "namedt"]).sort_values(["namedt", "permno"])
    names["permno"] = names["permno"].astype(int)
    names_pt = pd.merge_asof(
        crsp[["permno", "date"]].sort_values(["date", "permno"]),
        names[["permno", "namedt", "nameendt", "shrcd", "exchcd"]],
        by="permno",
        left_on="date",
        right_on="namedt",
        direction="backward",
    )
    keep = (
        (names_pt["date"] <= names_pt["nameendt"])
        & names_pt["shrcd"].isin([10, 11])
        & names_pt["exchcd"].isin([1, 2, 3])
    )
    return crsp.loc[keep.to_numpy()].copy()


def _sec_rows_for_cik(cik: str, delay_seconds: float, include_historical: bool) -> list[dict[str, Any]]:
    if include_historical:
        return all_submission_rows(cik, delay_seconds=delay_seconds)
    submissions = fetch_submissions(cik)
    rows = recent_filings_table(submissions)
    for row in rows:
        row["cik"] = str(cik).zfill(10)
    return rows


def _sec_metadata_pull(
    root: Path,
    ciks: list[str],
    start: str,
    end: str,
    delay_seconds: float,
    include_historical: bool = False,
) -> int:
    rows: list[dict[str, Any]] = []
    manifest_path = root / "manifests" / "sec" / "submissions_metadata.json"
    out_path = root / "data" / "sec" / "submissions_metadata.parquet"
    existing = read_json(manifest_path)
    if (
        existing.get("status") == "success"
        and existing.get("include_historical") == include_historical
        and out_path.exists()
    ):
        return int(existing.get("rows", 0))
    if out_path.with_suffix(".partial.parquet").exists():
        try:
            existing_frame = pd.read_parquet(out_path.with_suffix(".partial.parquet"))
            progress = read_json(manifest_path.with_suffix(".progress.json"))
            existing_mode = progress.get("include_historical")
            if existing_mode == include_historical:
                rows.extend(existing_frame.to_dict("records"))
        except Exception:
            rows = []
    processed = {str(row.get("cik", "")).zfill(10) for row in rows if row.get("cik")}
    progress = read_json(manifest_path.with_suffix(".progress.json"))
    resume_index = (
        int(progress.get("ciks_processed", 0))
        if progress.get("include_historical") == include_historical
        else 0
    )
    consecutive_failures = 0
    for idx, cik in enumerate(ciks, 1):
        if idx <= resume_index:
            continue
        cik = str(cik).zfill(10)
        if cik in processed:
            continue
        try:
            cik_rows = _sec_rows_for_cik(cik, delay_seconds, include_historical)
            rows.extend(
                row
                for row in cik_rows
                if row.get("form") in {"10-K", "10-K/A", "10-Q", "10-Q/A"}
                and start <= str(row.get("filing_date", "")) <= end
            )
            consecutive_failures = 0
        except requests.HTTPError as exc:
            code = exc.response.status_code if exc.response is not None else None
            write_manifest(
                manifest_path.with_suffix(".progress.json"),
                "failed",
                ciks_processed=idx,
                rows=int(len(rows)),
                error_type=type(exc).__name__,
                status_code=code,
                include_historical=include_historical,
            )
            if code in {403, 429}:
                raise
            consecutive_failures += 1
            if consecutive_failures >= 10:
                raise
        except Exception:
            consecutive_failures += 1
            if consecutive_failures >= 10:
                write_manifest(
                    manifest_path.with_suffix(".progress.json"),
                    "failed",
                    ciks_processed=idx,
                    rows=int(len(rows)),
                    error_type="consecutive_sec_metadata_failures",
                    include_historical=include_historical,
                )
                raise
        if idx % 100 == 0:
            temp = pd.DataFrame(rows)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            temp.to_parquet(out_path.with_suffix(".partial.parquet"), index=False)
            write_manifest(
                manifest_path.with_suffix(".progress.json"),
                "running",
                ciks_processed=idx,
                rows=int(len(temp)),
                include_historical=include_historical,
                output=str(out_path.with_suffix(".partial.parquet")),
            )
        time.sleep(delay_seconds)
    frame = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_path, index=False)
    write_manifest(
        manifest_path,
        "success",
        rows=int(len(frame)),
        ciks=int(len(ciks)),
        include_historical=include_historical,
        output=str(out_path),
    )
    return int(len(frame))


def _sec_item1a_pull(root: Path, delay_seconds: float, workers: int = 4) -> dict[str, int]:
    meta_path = root / "data" / "sec" / "submissions_metadata.parquet"
    if not meta_path.exists():
        return {}
    metadata = pd.read_parquet(meta_path)
    if metadata.empty:
        return {}
    metadata["filing_date"] = pd.to_datetime(metadata["filing_date"], errors="coerce")
    metadata = metadata.dropna(subset=["filing_date", "cik", "accession", "primary_document"])
    metadata = metadata[metadata["form"].isin(["10-K", "10-K/A", "10-Q", "10-Q/A"])]
    metadata = metadata.drop_duplicates(subset=["cik", "accession", "primary_document"])
    metadata["year"] = metadata["filing_date"].dt.year
    rows_by_year: dict[str, int] = {}
    rate_lock = threading.Lock()
    next_request_at = {"value": time.monotonic()}
    thread_local = threading.local()

    def wait_for_slot() -> None:
        with rate_lock:
            now = time.monotonic()
            wait = max(0.0, next_request_at["value"] - now)
            next_request_at["value"] = max(now, next_request_at["value"]) + delay_seconds
        if wait:
            time.sleep(wait)

    def failed_row(record: dict[str, Any], exc: Exception, status_code: int | None = None) -> dict[str, Any]:
        return {
            "cik": str(record["cik"]).zfill(10),
            "accession": record["accession"],
            "form": record["form"],
            "filing_date": record["filing_date"].date().isoformat(),
            "acceptance_datetime": record["acceptance_datetime"],
            "primary_document": record["primary_document"],
            "item_1a_text": "",
            "item_1a_chars": 0,
            "fetch_error_type": type(exc).__name__,
            "fetch_status_code": status_code,
        }

    def fetch_one(record: dict[str, Any]) -> dict[str, Any] | None:
        for attempt in range(3):
            wait_for_slot()
            session = getattr(thread_local, "session", None)
            if session is None:
                session = requests.Session()
                thread_local.session = session
            try:
                html = fetch_archive_document(
                    record["cik"],
                    record["accession"],
                    record["primary_document"],
                    session=session,
                )
                text = extract_item_1a(html_to_text(html))
                break
            except requests.HTTPError as exc:
                code = exc.response.status_code if exc.response is not None else None
                if code in {403, 429}:
                    raise
                if code and 500 <= code < 600 and attempt < 2:
                    time.sleep(1.0 + attempt)
                    continue
                return failed_row(record, exc, status_code=code)
            except requests.RequestException as exc:
                if attempt < 2:
                    time.sleep(1.0 + attempt)
                    continue
                return failed_row(record, exc)
            except Exception as exc:
                return failed_row(record, exc)
        return {
            "cik": str(record["cik"]).zfill(10),
            "accession": record["accession"],
            "form": record["form"],
            "filing_date": record["filing_date"].date().isoformat(),
            "acceptance_datetime": record["acceptance_datetime"],
            "primary_document": record["primary_document"],
            "item_1a_text": text,
            "item_1a_chars": len(text),
        }

    for year, group in metadata.groupby("year"):
        out = root / "data" / "sec" / "item1a" / f"year={int(year)}" / "part.parquet"
        manifest = root / "manifests" / "sec" / "item1a" / f"{int(year)}.json"
        existing = read_json(manifest)
        expected_accessions = {str(value) for value in group["accession"].dropna()}
        if existing.get("status") == "success" and out.exists():
            try:
                existing_frame = pd.read_parquet(out)
                observed_accessions = {
                    str(value) for value in existing_frame.get("accession", pd.Series(dtype=str)).dropna()
                }
                if not expected_accessions - observed_accessions:
                    rows_by_year[str(int(year))] = int(existing.get("rows", 0))
                    continue
            except Exception:
                pass
        rows: list[dict[str, Any]] = []
        partial = out.with_suffix(".partial.parquet")
        resume_frames: list[pd.DataFrame] = []
        for resume_path in [partial, out]:
            if not resume_path.exists():
                continue
            try:
                resume_frames.append(pd.read_parquet(resume_path))
            except Exception:
                continue
        if resume_frames:
            rows.extend(max(resume_frames, key=len).to_dict("records"))
        completed = {str(row.get("accession")) for row in rows if row.get("accession")}
        records = [
            {
                "cik": str(row.cik).zfill(10),
                "accession": row.accession,
                "form": row.form,
                "filing_date": row.filing_date,
                "acceptance_datetime": row.acceptance_datetime,
                "primary_document": row.primary_document,
            }
            for row in group.sort_values("filing_date").itertuples(index=False)
            if row.accession not in completed and row.primary_document
        ]
        failures = 0
        processed = 0
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            futures = {pool.submit(fetch_one, record): record for record in records}
            for future in as_completed(futures):
                record = futures[future]
                processed += 1
                try:
                    result = future.result()
                    if result is not None:
                        rows.append(result)
                    if result and result.get("fetch_error_type"):
                        failures += 1
                    else:
                        failures = 0
                except requests.HTTPError as exc:
                    code = exc.response.status_code if exc.response is not None else None
                    if code in {403, 429}:
                        write_manifest(
                            manifest,
                            "failed",
                            rows=int(len(rows)),
                            reason="sec_block_or_rate_limit",
                            status_code=code,
                        )
                        raise
                    failures += 1
                    rows.append(failed_row(record, exc, status_code=code))
                    if failures >= 25:
                        write_manifest(
                            manifest,
                            "failed",
                            rows=int(len(rows)),
                            reason="25_consecutive_sec_fetch_failures",
                            status_code=code,
                            last_accession=record["accession"],
                        )
                        raise
                except Exception as exc:
                    failures += 1
                    rows.append(failed_row(record, exc))
                    if failures >= 25:
                        write_manifest(
                            manifest,
                            "failed",
                            rows=int(len(rows)),
                            reason="25_consecutive_sec_fetch_failures",
                            last_accession=record["accession"],
                        )
                        raise
                if processed % 100 == 0:
                    temp = pd.DataFrame(rows)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    temp.to_parquet(partial, index=False)
                    write_manifest(
                        manifest.with_suffix(".progress.json"),
                        "running",
                        year=int(year),
                        filings_processed=int(processed + len(completed)),
                        rows=int(len(temp)),
                        output=str(partial),
                        workers=int(workers),
                        delay_seconds=delay_seconds,
                    )
        if rows:
            temp = pd.DataFrame(rows)
            out.parent.mkdir(parents=True, exist_ok=True)
            temp.to_parquet(partial, index=False)
        frame = pd.DataFrame(rows)
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(out, index=False)
        observed_accessions = {
            str(value) for value in frame.get("accession", pd.Series(dtype=str)).dropna()
        }
        missing_accessions = sorted(expected_accessions - observed_accessions)
        error_count = (
            int(frame["fetch_error_type"].notna().sum()) if "fetch_error_type" in frame.columns else 0
        )
        write_manifest(
            manifest,
            "success" if not missing_accessions else "partial",
            year=int(year),
            rows=int(len(frame)),
            metadata_unique_accessions=int(len(expected_accessions)),
            item1a_unique_accessions=int(len(observed_accessions)),
            missing_unique_accessions=int(len(missing_accessions)),
            fetch_error_count=error_count,
            output=str(out),
            workers=int(workers),
            delay_seconds=delay_seconds,
        )
        rows_by_year[str(int(year))] = int(len(frame))
    return rows_by_year


def _seed_topic_exposure_build(root: Path, taxonomy: dict[str, Any], workers: int = 1) -> dict[str, int]:
    in_root = root / "data" / "sec" / "item1a"
    rows_by_year: dict[str, int] = {}
    for file in _parquet_tree(in_root):
        year_part = next((part for part in file.parts if part.startswith("year=")), None)
        if not year_part:
            continue
        year = year_part.split("=", 1)[1]
        out = root / "data" / "features" / "topic_scores" / f"year={year}" / "part.parquet"
        manifest = root / "manifests" / "features" / "topic_scores" / f"{year}.json"
        existing = read_json(manifest)
        if existing.get("status") == "success" and out.exists():
            rows_by_year[year] = int(existing.get("rows", 0))
            continue
        filings = pd.read_parquet(file)
        records = filings.to_dict("records")
        rows: list[dict[str, Any]] = []
        worker_count = max(1, int(workers))
        if worker_count == 1 or len(records) < 500:
            for record in records:
                rows.extend(_score_topic_record(record, taxonomy))
        else:
            with ProcessPoolExecutor(
                max_workers=worker_count,
                initializer=_topic_worker_init,
                initargs=(taxonomy,),
            ) as pool:
                for result in pool.map(_score_topic_record, records, chunksize=50):
                    rows.extend(result)
        frame = pd.DataFrame(rows)
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(out, index=False)
        write_manifest(
            manifest,
            "success",
            year=int(year),
            rows=int(len(frame)),
            filings=int(len(filings)),
            method="seed",
            workers=int(worker_count),
            output=str(out),
        )
        rows_by_year[year] = int(len(frame))
    return rows_by_year


def _embedding_topic_exposure_build(
    root: Path,
    taxonomy: dict[str, Any],
    *,
    model_name: str,
    max_sentences: int,
    batch_size: int,
) -> dict[str, int]:
    from sentence_transformers import SentenceTransformer

    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        cuda_devices = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception:
        device = "cpu"
        cuda_devices = 0

    model = SentenceTransformer(
        model_name,
        device=device,
        cache_folder=str(root / ".cache" / "huggingface"),
    )
    seed_texts = topic_seed_texts(taxonomy)
    topic_names = list(seed_texts)
    topic_vectors_raw = model.encode(
        [seed_texts[name] for name in topic_names],
        batch_size=min(max(1, int(batch_size)), max(1, len(topic_names))),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    topic_vectors = {topic: topic_vectors_raw[idx] for idx, topic in enumerate(topic_names)}

    in_root = root / "data" / "sec" / "item1a"
    rows_by_year: dict[str, int] = {}
    for file in _parquet_tree(in_root):
        year_part = next((part for part in file.parts if part.startswith("year=")), None)
        if not year_part:
            continue
        year = year_part.split("=", 1)[1]
        out = root / "data" / "features" / "topic_scores" / f"year={year}" / "part.parquet"
        embed_out = (
            root / "data" / "features" / "filing_embeddings" / f"year={year}" / "part.parquet"
        )
        manifest = root / "manifests" / "features" / "topic_scores" / f"{year}.json"
        existing = read_json(manifest)
        if (
            existing.get("status") == "success"
            and existing.get("method") == "embedding_taxonomy"
            and existing.get("model") == model_name
            and out.exists()
            and embed_out.exists()
        ):
            rows_by_year[year] = int(existing.get("rows", 0))
            continue

        filings = pd.read_parquet(file)
        records = filings.to_dict("records")
        sentence_texts: list[str] = []
        spans: list[tuple[int, int, int, int]] = []
        for record in records:
            text = str(record.get("item_1a_text") or "")
            sentences = split_sentences(text)
            full_count = len(sentences)
            selected = sentences
            if len(sentences) > max_sentences:
                selected = representative_sentences(text, max_sentences=max_sentences)
            start = len(sentence_texts)
            sentence_texts.extend(selected)
            spans.append((start, len(sentence_texts), full_count, len(selected)))

        if sentence_texts:
            sentence_vectors = model.encode(
                sentence_texts,
                batch_size=max(1, int(batch_size)),
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        else:
            sentence_vectors = np.empty((0, len(topic_vectors_raw[0])), dtype="float32")

        topic_rows: list[dict[str, Any]] = []
        embedding_rows: list[dict[str, Any]] = []
        for record, (start, end, full_count, sampled_count) in zip(records, spans):
            vectors = sentence_vectors[start:end]
            scores = score_topics_from_embeddings(
                str(record.get("item_1a_text") or ""),
                taxonomy,
                vectors,
                topic_vectors,
            )
            if not scores.empty:
                scores["cik"] = str(record.get("cik", "")).zfill(10)
                scores["accession"] = record.get("accession")
                scores["form"] = record.get("form")
                scores["filing_date"] = record.get("filing_date")
                scores["acceptance_datetime"] = record.get("acceptance_datetime")
                scores["effective_date"] = _effective_date_from_record(record)
                scores["item_1a_chars"] = record.get("item_1a_chars")
                scores["full_sentence_count"] = full_count
                scores["sampled_sentence_count"] = sampled_count
                topic_rows.extend(scores.to_dict("records"))
            if len(vectors):
                doc_vector = np.asarray(vectors, dtype="float32").mean(axis=0)
            else:
                doc_vector = np.zeros(len(topic_vectors_raw[0]), dtype="float32")
            embedding_rows.append(
                {
                    "cik": str(record.get("cik", "")).zfill(10),
                    "accession": record.get("accession"),
                    "form": record.get("form"),
                    "filing_date": record.get("filing_date"),
                    "acceptance_datetime": record.get("acceptance_datetime"),
                    "effective_date": _effective_date_from_record(record),
                    "item_1a_chars": record.get("item_1a_chars"),
                    "full_sentence_count": full_count,
                    "sampled_sentence_count": sampled_count,
                    "embedding_model": model_name,
                    "embedding": doc_vector.astype("float32").tolist(),
                }
            )

        frame = pd.DataFrame(topic_rows)
        embedding_frame = pd.DataFrame(embedding_rows)
        out.parent.mkdir(parents=True, exist_ok=True)
        embed_out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(out, index=False)
        embedding_frame.to_parquet(embed_out, index=False)
        write_manifest(
            manifest,
            "success",
            year=int(year),
            rows=int(len(frame)),
            filings=int(len(filings)),
            embedding_rows=int(len(embedding_frame)),
            model=model_name,
            method="embedding_taxonomy",
            workers=1,
            max_sentences_per_filing=int(max_sentences),
            batch_size=int(batch_size),
            device=device,
            cuda_devices=cuda_devices,
            output=str(out),
            embedding_output=str(embed_out),
        )
        rows_by_year[year] = int(len(frame))
    return rows_by_year


def _topic_exposure_build(
    root: Path,
    taxonomy: dict[str, Any],
    workers: int = 1,
    method: str = "seed",
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    max_sentences: int = 32,
    batch_size: int = 512,
) -> dict[str, int]:
    if method in {"embedding", "auto"}:
        try:
            return _embedding_topic_exposure_build(
                root,
                taxonomy,
                model_name=model_name,
                max_sentences=max_sentences,
                batch_size=batch_size,
            )
        except ImportError:
            fallback = root / "manifests" / "features" / "topic_scores" / "embedding_fallback.json"
            write_manifest(
                fallback,
                "partial",
                reason="sentence_transformers_unavailable",
                fallback_method="seed",
            )
            if method == "embedding":
                raise
        except Exception as exc:
            fallback = root / "manifests" / "features" / "topic_scores" / "embedding_fallback.json"
            write_manifest(
                fallback,
                "failed",
                reason="embedding_topic_build_failed",
                error_type=type(exc).__name__,
                error=str(exc)[:240],
                fallback_method="seed",
            )
            if method == "embedding":
                raise
    return _seed_topic_exposure_build(root, taxonomy, workers=workers)


def _build_monthly_panel(root: Path) -> int:
    crsp = _read_parquet_tree(root / "data" / "wrds" / "crsp_monthly")
    topics = _read_parquet_tree(root / "data" / "features" / "topic_scores")
    company_path = root / "data" / "wrds" / "comp_company_cik.parquet"
    ccm = _read_parquet_tree(root / "data" / "wrds" / "ccm_link")
    names = _read_parquet_tree(root / "data" / "wrds" / "crsp_names")
    if crsp.empty or topics.empty or not company_path.exists() or ccm.empty:
        return 0
    company = pd.read_parquet(company_path)
    crsp.columns = [col.lower() for col in crsp.columns]
    topics.columns = [col.lower() for col in topics.columns]
    company.columns = [col.lower() for col in company.columns]
    ccm.columns = [col.lower() for col in ccm.columns]
    if not {"permno", "date", "ret"}.issubset(crsp.columns):
        return 0
    if not {"cik", "gvkey"}.issubset(company.columns):
        return 0
    if not {"gvkey", "lpermno"}.issubset(ccm.columns):
        return 0

    topics["filing_date"] = _to_naive_date(topics["filing_date"])
    if "effective_date" in topics.columns:
        topics["effective_date"] = _to_naive_date(topics["effective_date"])
    else:
        topics["effective_date"] = pd.NaT
    if "acceptance_datetime" in topics.columns:
        accepted = _to_naive_date(topics["acceptance_datetime"])
        topics["effective_date"] = topics["effective_date"].fillna(accepted)
    topics["effective_date"] = topics["effective_date"].fillna(topics["filing_date"])
    exposures = (
        topics.pivot_table(
            index=["cik", "accession", "form", "filing_date", "effective_date"],
            columns="topic",
            values="exposure",
            aggfunc="mean",
        )
        .reset_index()
        .dropna(subset=["effective_date"])
    )
    exposures["cik"] = exposures["cik"].astype(str).str.zfill(10)
    company["cik"] = company["cik"].astype(str).str.extract(r"(\d+)")[0].str.zfill(10)
    company = company.dropna(subset=["cik", "gvkey"]).drop_duplicates(["cik", "gvkey"])
    filings = exposures.merge(company[["cik", "gvkey"]], on="cik", how="left").dropna(subset=["gvkey"])

    ccm = ccm.rename(columns={"lpermno": "permno"})
    if "linkdt" in ccm.columns:
        ccm["linkdt"] = pd.to_datetime(ccm["linkdt"], errors="coerce")
    else:
        ccm["linkdt"] = pd.Timestamp("1900-01-01")
    if "linkenddt" in ccm.columns:
        ccm["linkenddt"] = pd.to_datetime(ccm["linkenddt"], errors="coerce").fillna(pd.Timestamp("2100-01-01"))
    else:
        ccm["linkenddt"] = pd.Timestamp("2100-01-01")
    if "linktype" in ccm.columns:
        ccm = ccm[ccm["linktype"].isin(["LU", "LC", "LS"])]
    if "linkprim" in ccm.columns:
        ccm = ccm[ccm["linkprim"].isin(["P", "C"])]
    links = filings.merge(ccm, on="gvkey", how="inner")
    links = links[(links["effective_date"] >= links["linkdt"]) & (links["effective_date"] <= links["linkenddt"])]
    topic_cols = [
        col
        for col in exposures.columns
        if col not in {"cik", "accession", "form", "filing_date", "effective_date"}
    ]
    links = links[["permno", "effective_date", "accession", "form", *topic_cols]].dropna(subset=["permno"])
    links["permno"] = pd.to_numeric(links["permno"], errors="coerce")
    links = links.dropna(subset=["permno"]).sort_values(["permno", "effective_date"])
    links["permno"] = links["permno"].astype(int)

    crsp["date"] = pd.to_datetime(crsp["date"], errors="coerce")
    crsp["permno"] = pd.to_numeric(crsp["permno"], errors="coerce")
    crsp = crsp.dropna(subset=["permno", "date"]).sort_values(["date", "permno"])
    crsp["permno"] = crsp["permno"].astype(int)
    crsp = _apply_crsp_names_filter(crsp, names)
    for col in ["ret", "retx", "dlret", "prc", "shrout"]:
        if col in crsp.columns:
            crsp[col] = pd.to_numeric(crsp[col], errors="coerce")
    if "dlret" in crsp.columns:
        crsp["ret_adj"] = (1 + crsp["ret"].fillna(0)) * (1 + crsp["dlret"].fillna(0)) - 1
    else:
        crsp["ret_adj"] = crsp["ret"]
    if {"prc", "shrout"}.issubset(crsp.columns):
        crsp["market_equity"] = crsp["prc"].abs() * crsp["shrout"]
    if {"vol", "shrout"}.issubset(crsp.columns):
        crsp["turnover"] = pd.to_numeric(crsp["vol"], errors="coerce") / crsp["shrout"].where(
            crsp["shrout"] > 0
        )
    if {"ret_adj", "vol", "prc"}.issubset(crsp.columns):
        dollar_volume = pd.to_numeric(crsp["vol"], errors="coerce") * crsp["prc"].abs()
        crsp["amihud_illiq"] = crsp["ret_adj"].abs() / dollar_volume.where(dollar_volume > 0)

    factors = _read_monthly_factors(root)
    if not factors.empty:
        crsp = crsp.merge(factors, on="date", how="left")
        if "rf" in crsp.columns:
            crsp["ret_excess"] = crsp["ret_adj"] - crsp["rf"]

    panel = pd.merge_asof(
        crsp.sort_values(["date", "permno"]),
        links.sort_values(["effective_date", "permno"]),
        by="permno",
        left_on="date",
        right_on="effective_date",
        direction="backward",
    )
    panel = panel.sort_values(["permno", "date"])
    panel["ret_fwd_1m"] = _future_compound_return(panel, 1)
    panel["ret_fwd_3m"] = _future_compound_return(panel, 3)
    panel["momentum_12_2"] = panel.groupby("permno")["ret_adj"].transform(
        lambda x: x.shift(2).rolling(11, min_periods=8).apply(
            lambda values: float(np.prod(1 + values) - 1),
            raw=True,
        )
    )
    if "ret_excess" in panel.columns:
        panel["ret_fwd_excess_1m"] = panel.groupby("permno")["ret_excess"].shift(-1)
        panel["ret_fwd_excess_3m"] = panel.groupby("permno")["ret_excess"].transform(
            lambda x: (1 + x.shift(-1)) * (1 + x.shift(-2)) * (1 + x.shift(-3)) - 1
        )
    for topic in topic_cols:
        panel[f"d_{topic}"] = panel.groupby("permno")[topic].transform(
            lambda x: x.fillna(0).diff()
        )

    controls = _build_accounting_controls(root)
    if not controls.empty:
        panel = pd.merge_asof(
            panel.sort_values(["date", "permno"]),
            controls.sort_values(["available_date", "permno"]),
            by="permno",
            left_on="date",
            right_on="available_date",
            direction="backward",
        ).sort_values(["permno", "date"])
        if {"book_equity", "market_equity"}.issubset(panel.columns):
            market_equity_m = (panel["market_equity"] / 1000).where(panel["market_equity"] > 0)
            panel["book_to_market"] = panel["book_equity"] / market_equity_m
    out = root / "data" / "panel" / "monthly_panel.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out, index=False)
    write_manifest(
        root / "manifests" / "panel" / "monthly_panel.json",
        "success",
        rows=int(len(panel)),
        permnos=int(panel["permno"].nunique()),
        topic_columns=topic_cols,
        exposure_change_columns=[f"d_{topic}" for topic in topic_cols],
        accounting_controls=sorted(
            col
            for col in [
                "book_to_market",
                "profitability",
                "investment",
                "leverage",
                "assets",
                "momentum_12_2",
                "turnover",
                "amihud_illiq",
            ]
            if col in panel.columns
        ),
        return_horizons=sorted(
            col
            for col in ["ret_fwd_1m", "ret_fwd_3m", "ret_fwd_excess_1m", "ret_fwd_excess_3m"]
            if col in panel.columns
        ),
        factor_columns=sorted(
            col for col in ["mkt_rf", "smb", "hml", "rmw", "cma", "mom", "rf"] if col in panel.columns
        ),
        output=str(out),
    )
    return int(len(panel))


def _topic_columns(frame: pd.DataFrame) -> list[str]:
    return [col for col in frame.columns if col in TOPIC_NAMES]


def _topic_analysis_subset(panel: pd.DataFrame, topic_cols: list[str], limit: int = 8) -> list[str]:
    ranked: list[tuple[int, int, str]] = []
    for topic in topic_cols:
        if topic not in panel.columns:
            continue
        values = pd.to_numeric(panel[topic], errors="coerce")
        ranked.append((int(values.notna().sum()), int(values.nunique(dropna=True)), topic))
    ranked = [row for row in ranked if row[0] > 0 and row[1] > 1]
    ranked.sort(key=lambda row: (row[0], row[1], row[2]), reverse=True)
    return [topic for _, _, topic in ranked[:limit]]


def _rank_ic_table(
    panel: pd.DataFrame,
    topic_cols: list[str],
    out_dir: Path,
    target_col: str = "ret_fwd_1m",
    label: str = "",
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for date, group in panel.dropna(subset=[target_col]).groupby("date"):
        for topic in topic_cols:
            g = group[[topic, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(g) < 50 or g[topic].nunique() < 5:
                continue
            rows.append(
                {
                    "date": date,
                    "topic": topic,
                    "rank_ic": g[topic].rank().corr(g[target_col].rank()),
                    "n": int(len(g)),
                }
            )
    table = pd.DataFrame(rows)
    if not table.empty:
        stem = f"{label}_" if label else ""
        table.to_csv(out_dir / f"{stem}rank_ic_by_topic_month.csv", index=False)
        summary = (
            table.groupby("topic")["rank_ic"]
            .agg(["mean", "std", "count"])
            .reset_index()
            .rename(columns={"count": "months"})
        )
        denom = (summary["std"] / np.sqrt(summary["months"])).replace(0, np.nan)
        summary["t_stat_naive"] = summary["mean"] / denom
        summary.to_csv(out_dir / f"{stem}rank_ic_summary.csv", index=False)
        return {"rank_ic_rows": int(len(table)), "rank_ic_topics": int(summary["topic"].nunique())}
    return {"rank_ic_rows": 0, "rank_ic_topics": 0}


def _decile_spread_table(
    panel: pd.DataFrame,
    topic_cols: list[str],
    out_dir: Path,
    fig_dir: Path,
    public_fig_dir: Path,
    target_col: str = "ret_fwd_1m",
    label: str = "",
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    memberships: list[pd.DataFrame] = []
    for date, group in panel.dropna(subset=[target_col]).groupby("date"):
        for topic in topic_cols:
            g = group[["permno", topic, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(g) < 100 or g[topic].nunique() < 10:
                continue
            try:
                bucket = pd.qcut(g[topic], 10, labels=False, duplicates="drop")
            except ValueError:
                continue
            tmp = g.assign(topic=topic, bucket=bucket)
            high = tmp.loc[tmp["bucket"] == tmp["bucket"].max(), target_col].mean()
            low = tmp.loc[tmp["bucket"] == tmp["bucket"].min(), target_col].mean()
            rows.append({"date": date, "topic": topic, "high_minus_low": high - low})
            memberships.append(tmp.assign(date=date)[["date", "permno", "topic", "bucket"]])
    spreads = pd.DataFrame(rows).sort_values(["topic", "date"]) if rows else pd.DataFrame()
    if spreads.empty:
        return {"decile_spread_rows": 0, "decile_spread_topics": 0}
    stem = f"{label}_" if label else ""
    spreads.to_csv(out_dir / f"{stem}topic_decile_spreads.csv", index=False)
    summary = (
        spreads.groupby("topic")["high_minus_low"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"count": "months"})
    )
    safe_std = summary["std"].replace(0, np.nan)
    summary["gross_sharpe_ann"] = summary["mean"] / safe_std * np.sqrt(12)
    summary["t_stat_naive"] = summary["mean"] / (safe_std / np.sqrt(summary["months"]))
    if memberships:
        member = pd.concat(memberships, ignore_index=True).sort_values(["topic", "permno", "date"])
        member["prev_bucket"] = member.groupby(["topic", "permno"])["bucket"].shift(1)
        turnover = member.dropna(subset=["prev_bucket"]).assign(changed=lambda x: x["bucket"] != x["prev_bucket"])
        if not turnover.empty:
            turn = turnover.groupby("topic")["changed"].mean().rename("bucket_turnover").reset_index()
            summary = summary.merge(turn, on="topic", how="left")
    summary.to_csv(out_dir / f"{stem}topic_decile_spread_summary.csv", index=False)
    lead = str(summary.sort_values("months", ascending=False).iloc[0]["topic"])
    lead_path = spreads[spreads["topic"] == lead].copy()
    if not lead_path.empty:
        lead_path["cum"] = (1 + lead_path["high_minus_low"].fillna(0)).cumprod() - 1
        fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
        ax.plot(lead_path["date"], lead_path["cum"], color="#8f3f2f")
        ax.set_title(f"{_pretty_label(lead)} Exposure Decile Spread")
        ax.set_ylabel("Cumulative return")
        ax.grid(alpha=0.25)
        fig_name = f"{lead}_{stem}decile_spread.png"
        _save_png_copies(fig, [fig_dir / fig_name, public_fig_dir / fig_name])
        plt.close(fig)
    return {
        "decile_spread_rows": int(len(spreads)),
        "decile_spread_topics": int(summary["topic"].nunique()),
    }


def _shock_topic(series_id: str) -> str | None:
    sid = series_id.upper()
    if any(key in sid for key in ["CPI", "PCE"]):
        return "inflation"
    if any(key in sid for key in ["FEDFUNDS", "DGS", "T10Y", "BAA"]):
        return "rates"
    if any(key in sid for key in ["UNRATE", "PAYEMS", "CES", "LNS"]):
        return "labor"
    if any(key in sid for key in ["OIL", "GAS", "EIA", "ENERGY"]):
        return "energy"
    if any(key in sid for key in ["NFCI", "CREDIT"]):
        return "financing"
    return None


def _macro_event_frame(
    root: Path,
    threshold: float = 1.5,
    max_events_per_topic: int | None = None,
) -> pd.DataFrame:
    shocks_path = root / "data" / "macro" / "macro_shocks.parquet"
    if not shocks_path.exists():
        return pd.DataFrame()
    shocks = pd.read_parquet(shocks_path)
    if shocks.empty or not {"series_id", "date", "shock_z36"}.issubset(shocks.columns):
        return pd.DataFrame()
    shocks = shocks.copy()
    shocks["topic"] = shocks["series_id"].astype(str).map(_shock_topic)
    shocks["event_date"] = pd.to_datetime(shocks["date"], errors="coerce").dt.normalize()
    shocks["shock_z36"] = pd.to_numeric(shocks["shock_z36"], errors="coerce")
    shocks = shocks.dropna(subset=["topic", "event_date", "shock_z36"])
    shocks = shocks[shocks["shock_z36"].abs() >= threshold]
    if shocks.empty:
        return pd.DataFrame()
    events = (
        shocks[["event_date", "topic", "series_id", "shock_z36"]]
        .drop_duplicates()
        .sort_values(["event_date", "topic", "series_id"])
        .reset_index(drop=True)
    )
    if max_events_per_topic and max_events_per_topic > 0:
        events["_abs_shock"] = events["shock_z36"].abs()
        events = (
            events.sort_values(["topic", "_abs_shock"], ascending=[True, False])
            .groupby("topic", group_keys=False)
            .head(max_events_per_topic)
            .drop(columns=["_abs_shock"])
            .sort_values(["event_date", "topic", "series_id"])
            .reset_index(drop=True)
        )
    return events


def _event_window_ranges(
    events: pd.DataFrame, pre_days: int = 5, post_days: int = 60
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    ranges = [
        (
            pd.Timestamp(row.event_date) - pd.Timedelta(days=pre_days),
            pd.Timestamp(row.event_date) + pd.Timedelta(days=post_days),
        )
        for row in events.itertuples(index=False)
    ]
    return _collapse_date_ranges(ranges)


def _pull_crsp_daily_event_windows(
    root: Path,
    schema: dict[str, Any],
    *,
    pre_days: int = 5,
    post_days: int = 60,
    event_threshold: float = 1.5,
    max_events_per_topic: int | None = None,
) -> dict[str, int]:
    events = _macro_event_frame(
        root,
        threshold=event_threshold,
        max_events_per_topic=max_events_per_topic,
    )
    summary_manifest = root / "manifests" / "wrds" / "crsp_daily_events.json"
    if events.empty:
        write_manifest(summary_manifest, "success", rows=0, event_count=0, reason="no_macro_events")
        return {}
    selected = schema.get("selected", {}).get("crsp_daily")
    lib, table = _split_table(selected)
    if not lib or not table:
        write_manifest(summary_manifest, "failed", rows=0, event_count=int(len(events)), reason="missing_crsp_daily_table")
        return {}
    available = _available_columns(schema, "crsp_daily")
    cols = _select_columns(available, ["permno", "permco", "date", "ret", "retx", "prc", "vol"])
    if "date" not in cols and "date" in available:
        cols.append("date")
    if not {"permno", "date", "ret"}.issubset(set(cols)):
        write_manifest(
            summary_manifest,
            "failed",
            rows=0,
            event_count=int(len(events)),
            reason="missing_required_crsp_daily_columns",
            columns=cols,
        )
        return {}

    intervals = _event_window_ranges(events, pre_days=pre_days, post_days=post_days)
    intervals_by_year: dict[int, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
    for start, end in intervals:
        for year in range(start.year, end.year + 1):
            year_start = pd.Timestamp(f"{year}-01-01")
            year_end = pd.Timestamp(f"{year}-12-31")
            clipped_start = max(start, year_start)
            clipped_end = min(end, year_end)
            if clipped_start <= clipped_end:
                intervals_by_year.setdefault(year, []).append((clipped_start, clipped_end))

    db = connect_wrds()
    rows_by_year: dict[str, int] = {}
    try:
        for year, year_intervals in sorted(intervals_by_year.items()):
            out = root / "data" / "wrds" / "crsp_daily_events" / f"year={year}" / "part.parquet"
            manifest = root / "manifests" / "wrds" / "crsp_daily_events" / f"{year}.json"
            existing = read_json(manifest)
            if existing.get("status") == "success" and out.exists():
                rows_by_year[str(year)] = int(existing.get("rows", 0))
                continue
            collapsed = _collapse_date_ranges(year_intervals)
            predicates = [
                f"(date between '{start.date().isoformat()}' and '{end.date().isoformat()}')"
                for start, end in collapsed
            ]
            query = f"select {', '.join(cols)} from {lib}.{table} where " + " or ".join(predicates)
            frame = db.raw_sql(query)
            if not frame.empty and "date" in frame.columns:
                frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
                keep = pd.Series(False, index=frame.index)
                for start, end in collapsed:
                    keep = keep | ((frame["date"] >= start) & (frame["date"] <= end))
                frame = frame.loc[keep].copy()
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(out.suffix + ".tmp")
            frame.to_parquet(tmp, index=False)
            os.replace(tmp, out)
            write_manifest(
                manifest,
                "success",
                rows=int(len(frame)),
                columns=list(frame.columns),
                output=str(out),
                query=query,
                event_count=int(len(events)),
                intervals=[(str(start.date()), str(end.date())) for start, end in collapsed],
            )
            rows_by_year[str(year)] = int(len(frame))
    finally:
        db.close()
    write_manifest(
        summary_manifest,
        "success",
        rows=int(sum(rows_by_year.values())),
        rows_by_year=rows_by_year,
        event_count=int(len(events)),
        pre_days=int(pre_days),
        post_days=int(post_days),
        event_threshold=float(event_threshold),
        max_events_per_topic=max_events_per_topic,
    )
    return rows_by_year


def _firm_topic_link_table(root: Path) -> tuple[pd.DataFrame, list[str]]:
    topics = _read_parquet_tree(root / "data" / "features" / "topic_scores")
    company_path = root / "data" / "wrds" / "comp_company_cik.parquet"
    ccm = _read_parquet_tree(root / "data" / "wrds" / "ccm_link")
    if topics.empty or not company_path.exists() or ccm.empty:
        return pd.DataFrame(), []
    company = pd.read_parquet(company_path)
    topics.columns = [col.lower() for col in topics.columns]
    company.columns = [col.lower() for col in company.columns]
    ccm.columns = [col.lower() for col in ccm.columns]
    if not {"cik", "gvkey"}.issubset(company.columns) or not {"gvkey", "lpermno"}.issubset(ccm.columns):
        return pd.DataFrame(), []
    topics["filing_date"] = _to_naive_date(topics["filing_date"])
    if "effective_date" in topics.columns:
        topics["effective_date"] = _to_naive_date(topics["effective_date"])
    else:
        topics["effective_date"] = pd.NaT
    if "acceptance_datetime" in topics.columns:
        topics["effective_date"] = topics["effective_date"].fillna(_to_naive_date(topics["acceptance_datetime"]))
    topics["effective_date"] = topics["effective_date"].fillna(topics["filing_date"])
    exposures = (
        topics.pivot_table(
            index=["cik", "accession", "form", "filing_date", "effective_date"],
            columns="topic",
            values="exposure",
            aggfunc="mean",
        )
        .reset_index()
        .dropna(subset=["effective_date"])
    )
    topic_cols = [
        col
        for col in exposures.columns
        if col not in {"cik", "accession", "form", "filing_date", "effective_date"}
    ]
    exposures["cik"] = exposures["cik"].astype(str).str.zfill(10)
    company["cik"] = company["cik"].astype(str).str.extract(r"(\d+)")[0].str.zfill(10)
    company = company.dropna(subset=["cik", "gvkey"]).drop_duplicates(["cik", "gvkey"])
    filings = exposures.merge(company[["cik", "gvkey"]], on="cik", how="left").dropna(subset=["gvkey"])

    ccm = ccm.rename(columns={"lpermno": "permno"})
    if "linkdt" in ccm.columns:
        ccm["linkdt"] = pd.to_datetime(ccm["linkdt"], errors="coerce")
    else:
        ccm["linkdt"] = pd.Timestamp("1900-01-01")
    if "linkenddt" in ccm.columns:
        ccm["linkenddt"] = pd.to_datetime(ccm["linkenddt"], errors="coerce").fillna(
            pd.Timestamp("2100-01-01")
        )
    else:
        ccm["linkenddt"] = pd.Timestamp("2100-01-01")
    if "linktype" in ccm.columns:
        ccm = ccm[ccm["linktype"].isin(["LU", "LC", "LS"])]
    if "linkprim" in ccm.columns:
        ccm = ccm[ccm["linkprim"].isin(["P", "C"])]
    links = filings.merge(ccm, on="gvkey", how="inner")
    links = links[(links["effective_date"] >= links["linkdt"]) & (links["effective_date"] <= links["linkenddt"])]
    links = links[["permno", "effective_date", "accession", "form", *topic_cols]].dropna(subset=["permno"])
    links["permno"] = pd.to_numeric(links["permno"], errors="coerce")
    links = links.dropna(subset=["permno"]).sort_values(["permno", "effective_date"])
    links["permno"] = links["permno"].astype(int)
    return links, topic_cols


def _build_daily_event_panel(
    root: Path,
    pre_days: int = 5,
    post_days: int = 60,
    event_threshold: float = 1.5,
    max_events_per_topic: int | None = None,
) -> int:
    daily = _read_parquet_tree(root / "data" / "wrds" / "crsp_daily_events")
    events = _macro_event_frame(
        root,
        threshold=event_threshold,
        max_events_per_topic=max_events_per_topic,
    )
    links, topic_cols = _firm_topic_link_table(root)
    names = _read_parquet_tree(root / "data" / "wrds" / "crsp_names")
    if daily.empty or events.empty or links.empty or not topic_cols:
        return 0
    daily.columns = [col.lower() for col in daily.columns]
    if not {"permno", "date", "ret"}.issubset(daily.columns):
        return 0
    daily["date"] = pd.to_datetime(daily["date"], errors="coerce").dt.normalize()
    daily["permno"] = pd.to_numeric(daily["permno"], errors="coerce")
    daily = daily.dropna(subset=["permno", "date"]).sort_values(["date", "permno"])
    daily["permno"] = daily["permno"].astype(int)
    for col in ["ret", "retx", "prc", "vol"]:
        if col in daily.columns:
            daily[col] = pd.to_numeric(daily[col], errors="coerce")
    daily["ret_adj"] = daily["ret"]
    daily = _apply_crsp_names_filter(daily, names)

    links = links.sort_values(["effective_date", "permno"])
    panels: list[pd.DataFrame] = []
    for event_id, row in enumerate(events.itertuples(index=False), start=1):
        event_date = pd.Timestamp(row.event_date)
        topic = str(row.topic)
        if topic not in topic_cols:
            continue
        start = event_date - pd.Timedelta(days=pre_days)
        end = event_date + pd.Timedelta(days=post_days)
        window = daily[(daily["date"] >= start) & (daily["date"] <= end)].copy()
        if window.empty:
            continue
        snapshot_base = (
            window[["permno"]]
            .drop_duplicates()
            .assign(event_date=event_date)
            .sort_values(["event_date", "permno"])
        )
        snapshot = pd.merge_asof(
            snapshot_base,
            links,
            by="permno",
            left_on="event_date",
            right_on="effective_date",
            direction="backward",
        )
        snapshot = snapshot.dropna(subset=[topic])
        if snapshot.empty:
            continue
        event_panel = window.merge(
            snapshot[["permno", "accession", "form", *topic_cols]],
            on="permno",
            how="inner",
        )
        event_panel["event_id"] = event_id
        event_panel["event_date"] = event_date
        event_panel["event_topic"] = topic
        event_panel["series_id"] = str(row.series_id)
        event_panel["event_shock_z36"] = float(row.shock_z36)
        event_panel["horizon_days"] = (event_panel["date"] - event_date).dt.days
        event_panel["event_topic_exposure"] = event_panel[topic]
        panels.append(event_panel)
    panel = pd.concat(panels, ignore_index=True) if panels else pd.DataFrame()
    out = root / "data" / "panel" / "daily_event_panel.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out, index=False)
    write_manifest(
        root / "manifests" / "panel" / "daily_event_panel.json",
        "success",
        rows=int(len(panel)),
        events=int(panel["event_id"].nunique()) if not panel.empty else 0,
        permnos=int(panel["permno"].nunique()) if not panel.empty and "permno" in panel.columns else 0,
        topic_columns=topic_cols,
        pre_days=int(pre_days),
        post_days=int(post_days),
        event_threshold=float(event_threshold),
        max_events_per_topic=max_events_per_topic,
        output=str(out),
    )
    return int(len(panel))


def _future_compound_return(panel: pd.DataFrame, months: int) -> pd.Series:
    work = panel[[col for col in ["permno", "date", "ret_adj"] if col in panel.columns]].copy()
    work["_orig_pos"] = np.arange(len(work))
    if "date" in work.columns:
        work["_sort_date"] = pd.to_datetime(work["date"], errors="coerce")
        sort_cols = ["permno", "_sort_date", "_orig_pos"]
    else:
        sort_cols = ["permno", "_orig_pos"]
    work["ret_adj"] = pd.to_numeric(work["ret_adj"], errors="coerce")
    work = work.sort_values(sort_cols)
    if months <= 1:
        work["_future_ret"] = work.groupby("permno", sort=False)["ret_adj"].shift(-1)
    else:
        work["_future_ret"] = work.groupby("permno", sort=False)["ret_adj"].transform(
            lambda x: (1 + x.shift(-1))
            .rolling(months, min_periods=months)
            .apply(np.prod, raw=True)
            .shift(-(months - 1))
            - 1
        )
    result = work.sort_values("_orig_pos")["_future_ret"]
    result.index = panel.index
    return result


def _event_month_response(root: Path, panel: pd.DataFrame, topic_cols: list[str], out_dir: Path) -> dict[str, Any]:
    shocks_path = root / "data" / "macro" / "macro_shocks.parquet"
    if not shocks_path.exists():
        return {"event_response_rows": 0}
    shocks = pd.read_parquet(shocks_path)
    if shocks.empty or not {"series_id", "date", "shock_z36"}.issubset(shocks.columns):
        return {"event_response_rows": 0}
    shocks = shocks.copy()
    shocks["topic"] = shocks["series_id"].astype(str).map(_shock_topic)
    shocks["date"] = pd.to_datetime(shocks["date"], errors="coerce")
    shocks["shock_z36"] = pd.to_numeric(shocks["shock_z36"], errors="coerce")
    shocks = shocks.dropna(subset=["topic", "date", "shock_z36"])
    shocks = shocks[shocks["topic"].isin(topic_cols) & (shocks["shock_z36"].abs() >= 1.5)]
    if shocks.empty:
        return {"event_response_rows": 0}
    shocks["month"] = shocks["date"].dt.to_period("M")
    event_months = (
        shocks.groupby(["topic", "month"])["shock_z36"]
        .mean()
        .reset_index()
        .sort_values(["topic", "month"])
    )
    work = panel.copy()
    work["month"] = pd.to_datetime(work["date"], errors="coerce").dt.to_period("M")
    rows: list[dict[str, Any]] = []
    for horizon in [1, 3]:
        y_col = f"ret_fwd_{horizon}m"
        work[y_col] = _future_compound_return(work, horizon)
        for row in event_months.itertuples(index=False):
            topic = str(row.topic)
            g = work.loc[work["month"] == row.month, ["permno", topic, y_col]].dropna()
            if len(g) < 100 or g[topic].nunique() < 5:
                continue
            try:
                buckets = pd.qcut(g[topic], 5, labels=False, duplicates="drop")
            except ValueError:
                continue
            tmp = g.assign(bucket=buckets)
            high = tmp.loc[tmp["bucket"] == tmp["bucket"].max(), y_col].mean()
            low = tmp.loc[tmp["bucket"] == tmp["bucket"].min(), y_col].mean()
            rows.append(
                {
                    "topic": topic,
                    "event_month": str(row.month),
                    "horizon_months": horizon,
                    "shock_z36": float(row.shock_z36),
                    "high_minus_low": float(high - low),
                    "n": int(len(g)),
                }
            )
    events = pd.DataFrame(rows)
    if events.empty:
        return {"event_response_rows": 0}
    events.to_csv(out_dir / "event_month_local_projection_proxy.csv", index=False)
    summary = (
        events.groupby(["topic", "horizon_months"])["high_minus_low"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"count": "events"})
    )
    denom = (summary["std"] / np.sqrt(summary["events"])).replace(0, np.nan)
    summary["t_stat_naive"] = summary["mean"] / denom
    summary.to_csv(out_dir / "event_month_response_summary.csv", index=False)
    return {
        "event_response_rows": int(len(events)),
        "event_response_topics": int(events["topic"].nunique()),
    }


def _robustness_summary(
    panel: pd.DataFrame,
    topic_cols: list[str],
    out_dir: Path,
    target_col: str = "ret_fwd_1m",
) -> dict[str, Any]:
    if not topic_cols:
        return {"robustness_specs": 0}
    specs = {"all": panel}
    if "form" in panel.columns:
        specs["10k_only"] = panel[panel["form"].astype(str).str.contains("10-K", na=False)]
    if "market_equity" in panel.columns:
        cutoff = panel["market_equity"].quantile(0.2)
        specs["exclude_bottom_size_quintile"] = panel[panel["market_equity"] > cutoff]
    specs["exclude_2008_2009"] = panel[~pd.to_datetime(panel["date"], errors="coerce").dt.year.isin([2008, 2009])]
    specs["exclude_2020_2021"] = panel[~pd.to_datetime(panel["date"], errors="coerce").dt.year.isin([2020, 2021])]
    rows = []
    for name, frame in specs.items():
        for topic in topic_cols:
            spreads = []
            for _, group in frame.dropna(subset=[topic, target_col]).groupby("date"):
                if len(group) < 50 or group[topic].nunique() < 5:
                    continue
                try:
                    bucket = pd.qcut(group[topic], 5, labels=False, duplicates="drop")
                except ValueError:
                    continue
                tmp = group.assign(bucket=bucket)
                spreads.append(
                    tmp.loc[tmp["bucket"] == tmp["bucket"].max(), target_col].mean()
                    - tmp.loc[tmp["bucket"] == tmp["bucket"].min(), target_col].mean()
                )
            s = pd.Series(spreads, dtype="float64")
            denom = s.std() / np.sqrt(s.count()) if s.count() > 1 else np.nan
            rows.append(
                {
                    "spec": name,
                    "topic": topic,
                    "months": int(s.count()),
                    "mean_spread": float(s.mean()) if not s.empty else None,
                    "t_stat_naive": float(s.mean() / denom) if denom and not np.isnan(denom) else None,
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "robustness_summary.csv", index=False)
    return {"robustness_specs": int(len(table)), "robustness_topics": int(table["topic"].nunique())}


def _placebo_timing_tests(
    panel: pd.DataFrame,
    topic_cols: list[str],
    out_dir: Path,
    target_col: str = "ret_fwd_1m",
) -> dict[str, Any]:
    if target_col not in panel.columns or "permno" not in panel.columns or "date" not in panel.columns:
        return {"placebo_timing_rows": 0, "placebo_timing_topics": 0}
    topics = _topic_analysis_subset(panel, topic_cols)
    if not topics:
        return {"placebo_timing_rows": 0, "placebo_timing_topics": 0}

    work = panel[["date", "permno", target_col, *topics]].copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.sort_values(["permno", "date"])
    rows: list[dict[str, Any]] = []
    timings = [("active", ""), ("lag1", "_lag1"), ("lead1_placebo", "_lead1_placebo")]
    for topic in topics:
        work[f"{topic}_lag1"] = work.groupby("permno")[topic].shift(1)
        work[f"{topic}_lead1_placebo"] = work.groupby("permno")[topic].shift(-1)
        for timing, suffix in timings:
            signal_col = topic if not suffix else f"{topic}{suffix}"
            for date, group in work.groupby("date"):
                g = group[[signal_col, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(g) < 50 or g[signal_col].nunique() < 5:
                    continue
                try:
                    bucket = pd.qcut(g[signal_col], 5, labels=False, duplicates="drop")
                except ValueError:
                    continue
                tmp = g.assign(bucket=bucket)
                high = tmp.loc[tmp["bucket"] == tmp["bucket"].max(), target_col].mean()
                low = tmp.loc[tmp["bucket"] == tmp["bucket"].min(), target_col].mean()
                rows.append(
                    {
                        "date": date,
                        "topic": topic,
                        "timing": timing,
                        "rank_ic": g[signal_col].rank().corr(g[target_col].rank()),
                        "high_minus_low": high - low,
                        "n": int(len(g)),
                    }
                )

    table = pd.DataFrame(rows)
    if table.empty:
        return {"placebo_timing_rows": 0, "placebo_timing_topics": 0}
    table = table.sort_values(["topic", "timing", "date"])
    table.to_csv(out_dir / "placebo_timing_by_topic_month.csv", index=False)
    summary = (
        table.groupby(["topic", "timing"])
        .agg(
            mean_rank_ic=("rank_ic", "mean"),
            mean_spread=("high_minus_low", "mean"),
            spread_std=("high_minus_low", "std"),
            months=("high_minus_low", "count"),
            mean_n=("n", "mean"),
        )
        .reset_index()
    )
    denom = (summary["spread_std"] / np.sqrt(summary["months"])).replace(0, np.nan)
    summary["spread_t_stat_naive"] = summary["mean_spread"] / denom
    summary.to_csv(out_dir / "placebo_timing_summary.csv", index=False)
    return {
        "placebo_timing_rows": int(len(table)),
        "placebo_timing_topics": int(table["topic"].nunique()),
        "placebo_timing_specs": int(summary.groupby(["topic", "timing"]).ngroups),
    }


def _heterogeneity_spread_tests(
    panel: pd.DataFrame,
    topic_cols: list[str],
    out_dir: Path,
    target_col: str = "ret_fwd_1m",
) -> dict[str, Any]:
    if target_col not in panel.columns or "date" not in panel.columns:
        return {"heterogeneity_rows": 0, "heterogeneity_topics": 0}
    topics = _topic_analysis_subset(panel, topic_cols)
    if not topics:
        return {"heterogeneity_rows": 0, "heterogeneity_topics": 0}

    split_sources = [col for col in ["market_equity", "book_to_market"] if col in panel.columns]
    if not split_sources:
        return {"heterogeneity_rows": 0, "heterogeneity_topics": 0}
    work = panel[["date", target_col, *topics, *split_sources]].copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    split_cols: list[tuple[str, str]] = []
    if "market_equity" in work.columns:
        values = pd.to_numeric(work["market_equity"], errors="coerce")
        med = values.groupby(work["date"]).transform("median")
        valid = values.notna() & med.notna()
        group = pd.Series(pd.NA, index=work.index, dtype="object")
        group.loc[valid & (values <= med)] = "small_me"
        group.loc[valid & (values > med)] = "large_me"
        work["size_group"] = group
        split_cols.append(("size", "size_group"))
    if "book_to_market" in work.columns:
        values = pd.to_numeric(work["book_to_market"], errors="coerce")
        med = values.groupby(work["date"]).transform("median")
        valid = values.notna() & med.notna()
        group = pd.Series(pd.NA, index=work.index, dtype="object")
        group.loc[valid & (values <= med)] = "low_bm"
        group.loc[valid & (values > med)] = "high_bm"
        work["bm_group"] = group
        split_cols.append(("book_to_market", "bm_group"))

    rows: list[dict[str, Any]] = []
    for split_name, split_col in split_cols:
        for (date, subgroup), group in work.dropna(subset=[split_col]).groupby(["date", split_col]):
            for topic in topics:
                g = group[[topic, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(g) < 50 or g[topic].nunique() < 5:
                    continue
                try:
                    bucket = pd.qcut(g[topic], 5, labels=False, duplicates="drop")
                except ValueError:
                    continue
                tmp = g.assign(bucket=bucket)
                high = tmp.loc[tmp["bucket"] == tmp["bucket"].max(), target_col].mean()
                low = tmp.loc[tmp["bucket"] == tmp["bucket"].min(), target_col].mean()
                rows.append(
                    {
                        "date": date,
                        "split": split_name,
                        "subsample": subgroup,
                        "topic": topic,
                        "high_minus_low": high - low,
                        "rank_ic": g[topic].rank().corr(g[target_col].rank()),
                        "n": int(len(g)),
                    }
                )

    table = pd.DataFrame(rows)
    if table.empty:
        return {"heterogeneity_rows": 0, "heterogeneity_topics": 0}
    table = table.sort_values(["split", "subsample", "topic", "date"])
    table.to_csv(out_dir / "heterogeneity_topic_spreads.csv", index=False)
    summary = (
        table.groupby(["split", "subsample", "topic"])["high_minus_low"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"count": "months", "mean": "mean_spread"})
    )
    denom = (summary["std"] / np.sqrt(summary["months"])).replace(0, np.nan)
    summary["t_stat_naive"] = summary["mean_spread"] / denom
    summary.to_csv(out_dir / "heterogeneity_topic_spread_summary.csv", index=False)
    return {
        "heterogeneity_rows": int(len(table)),
        "heterogeneity_topics": int(table["topic"].nunique()),
        "heterogeneity_specs": int(summary.groupby(["split", "subsample", "topic"]).ngroups),
    }


def _macro_conditioned_topic_spreads(
    root: Path,
    panel: pd.DataFrame,
    topic_cols: list[str],
    out_dir: Path,
    target_col: str = "ret_fwd_1m",
) -> dict[str, Any]:
    macro_path = root / "data" / "macro" / "macro_shocks.parquet"
    if target_col not in panel.columns or "date" not in panel.columns or not macro_path.exists():
        return {"macro_conditioned_rows": 0, "macro_conditioned_topics": 0}
    shocks = pd.read_parquet(macro_path)
    if shocks.empty or not {"series_id", "date", "shock_z36"}.issubset(shocks.columns):
        return {"macro_conditioned_rows": 0, "macro_conditioned_topics": 0}

    topics = _topic_analysis_subset(panel, topic_cols)
    if not topics:
        return {"macro_conditioned_rows": 0, "macro_conditioned_topics": 0}
    shocks = shocks.copy()
    shocks["topic"] = shocks["series_id"].astype(str).map(_shock_topic)
    shocks = shocks[shocks["topic"].isin(topics)].copy()
    shocks["shock_z36"] = pd.to_numeric(shocks["shock_z36"], errors="coerce")
    shocks["date"] = pd.to_datetime(shocks["date"], errors="coerce")
    shocks = shocks.dropna(subset=["date", "topic", "shock_z36"])
    if shocks.empty:
        return {"macro_conditioned_rows": 0, "macro_conditioned_topics": 0}
    shocks["month"] = shocks["date"] + pd.offsets.MonthEnd(0)
    shocks["shock_abs_z36"] = shocks["shock_z36"].abs()
    shocks = (
        shocks.sort_values("shock_abs_z36")
        .drop_duplicates(["month", "topic"], keep="last")
        [["month", "topic", "series_id", "shock_z36", "shock_abs_z36"]]
    )

    work = panel[["date", target_col, *topics]].copy()
    work["month"] = pd.to_datetime(work["date"], errors="coerce") + pd.offsets.MonthEnd(0)
    rows: list[dict[str, Any]] = []
    for topic in topics:
        shock_months = shocks[shocks["topic"] == topic]
        if shock_months.empty:
            continue
        for month, group in work.dropna(subset=[topic, target_col]).groupby("month"):
            g = group[[topic, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(g) < 50 or g[topic].nunique() < 5:
                continue
            try:
                bucket = pd.qcut(g[topic], 5, labels=False, duplicates="drop")
            except ValueError:
                continue
            tmp = g.assign(bucket=bucket)
            high = tmp.loc[tmp["bucket"] == tmp["bucket"].max(), target_col].mean()
            low = tmp.loc[tmp["bucket"] == tmp["bucket"].min(), target_col].mean()
            rows.append(
                {
                    "month": month,
                    "topic": topic,
                    "high_minus_low": high - low,
                    "rank_ic": g[topic].rank().corr(g[target_col].rank()),
                    "n": int(len(g)),
                }
            )

    spreads = pd.DataFrame(rows)
    if spreads.empty:
        return {"macro_conditioned_rows": 0, "macro_conditioned_topics": 0}
    table = spreads.merge(shocks, on=["month", "topic"], how="inner")
    if table.empty:
        return {"macro_conditioned_rows": 0, "macro_conditioned_topics": 0}
    table["shock_state"] = np.select(
        [
            table["shock_z36"] >= 1.5,
            table["shock_z36"] <= -1.5,
            table["shock_abs_z36"] >= 1.0,
        ],
        ["large_positive", "large_negative", "moderate_abs"],
        default="quiet_release",
    )
    table = table.sort_values(["topic", "month"])
    table.to_csv(out_dir / "macro_conditioned_topic_spreads.csv", index=False)
    summary = (
        table.groupby(["topic", "shock_state"])["high_minus_low"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"count": "months", "mean": "mean_spread"})
    )
    denom = (summary["std"] / np.sqrt(summary["months"])).replace(0, np.nan)
    summary["t_stat_naive"] = summary["mean_spread"] / denom
    summary.to_csv(out_dir / "macro_conditioned_topic_spread_summary.csv", index=False)
    return {
        "macro_conditioned_rows": int(len(table)),
        "macro_conditioned_topics": int(table["topic"].nunique()),
        "macro_conditioned_states": int(summary.groupby(["topic", "shock_state"]).ngroups),
    }


def _sample_and_topic_validation_tables(
    panel: pd.DataFrame, topic_cols: list[str], out_dir: Path
) -> dict[str, Any]:
    work = panel.copy()
    work["year"] = pd.to_datetime(work["date"], errors="coerce").dt.year
    active = work[topic_cols].notna().any(axis=1) if topic_cols else pd.Series(False, index=work.index)
    sample = (
        work.assign(active_topic_exposure=active)
        .groupby("year")
        .agg(
            rows=("permno", "size"),
            permnos=("permno", "nunique"),
            active_exposure_rows=("active_topic_exposure", "sum"),
            filings=("accession", "nunique"),
        )
        .reset_index()
    )
    sample["active_exposure_share"] = sample["active_exposure_rows"] / sample["rows"].replace(0, np.nan)
    sample.to_csv(out_dir / "sample_counts_by_year.csv", index=False)

    topic_rows: list[dict[str, Any]] = []
    for topic in topic_cols:
        values = pd.to_numeric(work[topic], errors="coerce")
        change_col = f"d_{topic}"
        changes = (
            pd.to_numeric(work[change_col], errors="coerce")
            if change_col in work.columns
            else pd.Series(np.nan, index=work.index)
        )
        topic_rows.append(
            {
                "topic": topic,
                "nonmissing_rows": int(values.notna().sum()),
                "mean_exposure": float(values.mean()) if values.notna().any() else np.nan,
                "p90_exposure": float(values.quantile(0.90)) if values.notna().any() else np.nan,
                "mean_abs_monthly_change": float(changes.abs().mean())
                if changes.notna().any()
                else np.nan,
            }
        )
    topic_table = pd.DataFrame(topic_rows)
    topic_table.to_csv(out_dir / "topic_validation_summary.csv", index=False)
    if topic_cols:
        by_year = work.groupby("year")[topic_cols].mean().reset_index()
        by_year.to_csv(out_dir / "topic_exposure_by_year.csv", index=False)
    return {
        "sample_years": int(sample["year"].nunique()) if not sample.empty else 0,
        "sample_rows": int(sample["rows"].sum()) if not sample.empty else 0,
        "topic_validation_topics": int(len(topic_rows)),
    }


def _factor_adjusted_long_short(
    root: Path,
    long_short: pd.DataFrame,
    out_dir: Path,
    lead_topic: str,
) -> dict[str, Any]:
    factors = _read_monthly_factors(root)
    if long_short.empty or factors.empty:
        return {"factor_alpha_terms": 0}
    factor_cols = [col for col in ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"] if col in factors.columns]
    if not factor_cols:
        return {"factor_alpha_terms": 0}
    work = long_short[["date", "long_short"]].merge(
        factors[["date", *factor_cols]], on="date", how="inner"
    )
    work = work.replace([np.inf, -np.inf], np.nan).dropna(subset=["long_short", *factor_cols])
    if len(work) <= len(factor_cols) + 6:
        return {"factor_alpha_terms": 0}
    x = np.column_stack([np.ones(len(work)), work[factor_cols].to_numpy(float)])
    y = work["long_short"].to_numpy(float)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    resid = y - x @ beta
    dof = max(1, len(work) - x.shape[1])
    sigma2 = float(resid.T @ resid / dof)
    xtx_inv = np.linalg.pinv(x.T @ x)
    se = np.sqrt(np.diag(sigma2 * xtx_inv))
    terms = ["alpha", *factor_cols]
    table = pd.DataFrame(
        {
            "term": terms,
            "estimate": beta,
            "std_error": se,
            "t_stat": np.divide(beta, se, out=np.full_like(beta, np.nan), where=se != 0),
            "topic": lead_topic,
            "months": int(len(work)),
        }
    )
    table.to_csv(out_dir / f"{lead_topic}_factor_adjusted_long_short.csv", index=False)
    return {
        "factor_alpha_terms": int(len(table)),
        "factor_alpha_months": int(len(work)),
        "factor_alpha_topic": lead_topic,
    }


def _topic_managed_factor_discovery(
    panel: pd.DataFrame,
    topic_cols: list[str],
    out_dir: Path,
    fig_dir: Path,
    public_fig_dir: Path,
    target_col: str,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for date, group in panel.dropna(subset=[target_col]).groupby("date"):
        for topic in topic_cols:
            g = group[[topic, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(g) < 100 or g[topic].nunique() < 5:
                continue
            try:
                bucket = pd.qcut(g[topic], 5, labels=False, duplicates="drop")
            except ValueError:
                continue
            tmp = g.assign(bucket=bucket)
            high = tmp.loc[tmp["bucket"] == tmp["bucket"].max(), target_col].mean()
            low = tmp.loc[tmp["bucket"] == tmp["bucket"].min(), target_col].mean()
            rows.append({"date": date, "topic": topic, "long_short": high - low, "n": int(len(g))})
    returns = pd.DataFrame(rows)
    if returns.empty:
        return {"topic_factor_rows": 0, "topic_factor_topics": 0}

    returns = returns.sort_values(["topic", "date"])
    returns.to_csv(out_dir / "topic_managed_portfolio_returns.csv", index=False)
    summary = (
        returns.groupby("topic")["long_short"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"count": "months"})
    )
    safe_std = summary["std"].replace(0, np.nan)
    summary["gross_sharpe_ann"] = summary["mean"] / safe_std * np.sqrt(12)
    summary["t_stat_naive"] = summary["mean"] / (safe_std / np.sqrt(summary["months"]))
    summary.to_csv(out_dir / "topic_managed_portfolio_summary.csv", index=False)

    wide = returns.pivot(index="date", columns="topic", values="long_short").sort_index()
    min_months = min(24, max(3, int(len(wide) * 0.25)))
    valid_topics = [col for col in wide.columns if wide[col].notna().sum() >= min_months]
    if len(valid_topics) < 2:
        return {
            "topic_factor_rows": int(len(returns)),
            "topic_factor_topics": int(returns["topic"].nunique()),
            "topic_factor_pca_topics": int(len(valid_topics)),
        }

    x = wide[valid_topics].copy()
    x = x.fillna(x.mean()).fillna(0.0)
    x = x - x.mean()
    matrix = x.to_numpy(dtype=float)
    _, singular_values, vt = np.linalg.svd(matrix, full_matrices=False)
    factor_count = int(min(3, len(singular_values), len(valid_topics)))
    scores = matrix @ vt[:factor_count].T
    total_variance = float(np.sum(singular_values**2))
    explained = (
        (singular_values[:factor_count] ** 2) / total_variance
        if total_variance > 0
        else np.zeros(factor_count)
    )

    loading_rows = []
    for factor_idx in range(factor_count):
        for topic, loading in zip(valid_topics, vt[factor_idx]):
            loading_rows.append(
                {
                    "factor": f"topic_factor_{factor_idx + 1}",
                    "topic": topic,
                    "loading": float(loading),
                    "explained_variance_share": float(explained[factor_idx]),
                }
            )
    pd.DataFrame(loading_rows).to_csv(out_dir / "topic_factor_pca_loadings.csv", index=False)
    score_frame = pd.DataFrame(scores, columns=[f"topic_factor_{i + 1}" for i in range(factor_count)])
    score_frame.insert(0, "date", x.index)
    score_frame.to_csv(out_dir / "topic_factor_pca_scores.csv", index=False)

    fig, ax = plt.subplots(figsize=(10.5, 5.4), constrained_layout=True)
    for col in score_frame.columns[1:]:
        scaled = score_frame[col] / score_frame[col].std() if score_frame[col].std() else score_frame[col]
        ax.plot(score_frame["date"], scaled.cumsum(), label=_pretty_label(col))
    ax.set_title("Latent Topic-Managed Factors")
    ax.set_ylabel("Cumulative standardized score")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False)
    _save_png_copies(fig, [fig_dir / "latent_topic_factors.png", public_fig_dir / "latent_topic_factors.png"])
    plt.close(fig)

    return {
        "topic_factor_rows": int(len(returns)),
        "topic_factor_topics": int(returns["topic"].nunique()),
        "topic_factor_pca_topics": int(len(valid_topics)),
        "topic_factor_count": int(factor_count),
        "topic_factor_first_explained_variance": float(explained[0]) if len(explained) else None,
    }


def _daily_event_study_tables(
    root: Path,
    out_dir: Path,
    fig_dir: Path,
    public_fig_dir: Path,
    horizons: list[int] | None = None,
) -> dict[str, Any]:
    path = root / "data" / "panel" / "daily_event_panel.parquet"
    if not path.exists():
        return {"daily_event_panel_rows": 0}
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    public_fig_dir.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(path)
    if panel.empty or not {"event_id", "permno", "ret_adj", "event_topic_exposure"}.issubset(panel.columns):
        return {"daily_event_panel_rows": int(len(panel))}
    horizons = horizons or [1, 5, 20, 60]
    panel = panel.copy()
    panel["ret_adj"] = pd.to_numeric(panel["ret_adj"], errors="coerce")
    panel["event_topic_exposure"] = pd.to_numeric(panel["event_topic_exposure"], errors="coerce")
    panel["horizon_days"] = pd.to_numeric(panel["horizon_days"], errors="coerce")
    rows: list[dict[str, Any]] = []
    for horizon in horizons:
        hframe = panel[(panel["horizon_days"] >= 1) & (panel["horizon_days"] <= horizon)].dropna(
            subset=["ret_adj", "event_topic_exposure"]
        )
        if hframe.empty:
            continue
        firm_event = (
            hframe.groupby(["event_id", "permno", "event_topic", "series_id", "event_shock_z36", "event_topic_exposure"])[
                "ret_adj"
            ]
            .apply(lambda x: (1 + x.fillna(0)).prod() - 1)
            .rename("event_return")
            .reset_index()
        )
        for event_id, group in firm_event.groupby("event_id"):
            if len(group) < 50 or group["event_topic_exposure"].nunique() < 5:
                continue
            try:
                bucket = pd.qcut(group["event_topic_exposure"], 5, labels=False, duplicates="drop")
            except ValueError:
                continue
            tmp = group.assign(bucket=bucket)
            high = tmp.loc[tmp["bucket"] == tmp["bucket"].max(), "event_return"].mean()
            low = tmp.loc[tmp["bucket"] == tmp["bucket"].min(), "event_return"].mean()
            first = group.iloc[0]
            rows.append(
                {
                    "event_id": int(event_id),
                    "topic": str(first["event_topic"]),
                    "series_id": str(first["series_id"]),
                    "shock_z36": float(first["event_shock_z36"]),
                    "horizon_days": int(horizon),
                    "high_minus_low": float(high - low),
                    "n": int(len(group)),
                }
            )
    event_table = pd.DataFrame(rows)
    if event_table.empty:
        return {"daily_event_panel_rows": int(len(panel)), "daily_event_study_rows": 0}
    event_table.to_csv(out_dir / "daily_event_study_returns.csv", index=False)
    summary = (
        event_table.groupby(["topic", "horizon_days"])["high_minus_low"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"count": "events"})
    )
    denom = (summary["std"] / np.sqrt(summary["events"])).replace(0, np.nan)
    summary["t_stat_naive"] = summary["mean"] / denom
    summary.to_csv(out_dir / "daily_event_study_summary.csv", index=False)

    lead = str(summary.sort_values("events", ascending=False).iloc[0]["topic"])
    lead_summary = summary[summary["topic"] == lead].sort_values("horizon_days")
    if not lead_summary.empty:
        fig, ax = plt.subplots(figsize=(8.5, 5), constrained_layout=True)
        ax.plot(lead_summary["horizon_days"], lead_summary["mean"], marker="o", color="#2f6f6d")
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.set_title(f"{_pretty_label(lead)} Daily Event Response")
        ax.set_xlabel("Days after event")
        ax.set_ylabel("High-minus-low return")
        ax.grid(alpha=0.25)
        _save_png_copies(
            fig,
            [fig_dir / f"{lead}_daily_event_response.png", public_fig_dir / f"{lead}_daily_event_response.png"],
        )
        plt.close(fig)
    return {
        "daily_event_panel_rows": int(len(panel)),
        "daily_event_study_rows": int(len(event_table)),
        "daily_event_study_topics": int(event_table["topic"].nunique()),
    }


def _figure_quality_checks(root: Path) -> dict[str, Any]:
    figure_paths = sorted(
        {
            *list((root / "artifacts" / "figures").glob("*.png")),
            *list((root / "docs" / "figures").glob("*.png")),
        }
    )
    rows: list[dict[str, Any]] = []
    for path in figure_paths:
        row: dict[str, Any] = {
            "path": str(path.relative_to(root)),
            "bytes": int(path.stat().st_size),
            "readable": False,
            "height": None,
            "width": None,
            "pixel_std": None,
        }
        try:
            image = plt.imread(path)
            row["readable"] = True
            row["height"] = int(image.shape[0]) if image.ndim >= 2 else None
            row["width"] = int(image.shape[1]) if image.ndim >= 2 else None
            row["pixel_std"] = float(np.nanstd(image))
        except Exception as exc:
            row["error_type"] = type(exc).__name__
        rows.append(row)
    table = pd.DataFrame(rows)
    out = root / "artifacts" / "tables" / "figure_quality_checks.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    if table.empty:
        passing = False
        nonempty = 0
    else:
        nonempty = int((table["bytes"] > 0).sum())
        passing = bool(
            table["readable"].all()
            and (table["bytes"] > 0).all()
            and table["height"].notna().all()
            and table["width"].notna().all()
            and (table["pixel_std"].fillna(0) > 0).all()
        )
    write_manifest(
        root / "manifests" / "results" / "figure_quality.json",
        "success" if passing else "partial",
        figures=int(len(table)),
        nonempty_figures=nonempty,
        output=str(out),
    )
    return {
        "figure_quality_rows": int(len(table)),
        "figure_quality_pass": passing,
        "public_figure_count": int(len(list((root / "docs" / "figures").glob("*.png")))),
    }


def _embedding_pca_figure(
    root: Path,
    out_dir: Path,
    fig_dir: Path,
    public_fig_dir: Path,
    max_points: int = 5000,
) -> dict[str, Any]:
    embeddings = _read_parquet_tree(root / "data" / "features" / "filing_embeddings")
    if embeddings.empty or "embedding" not in embeddings.columns:
        return {"embedding_pca_rows": 0}
    embeddings = embeddings.dropna(subset=["embedding"]).copy()
    if embeddings.empty:
        return {"embedding_pca_rows": 0}
    if len(embeddings) > max_points:
        embeddings = embeddings.sample(max_points, random_state=1378).sort_values(
            [col for col in ["filing_date", "accession"] if col in embeddings.columns]
        )
    try:
        matrix = np.vstack(embeddings["embedding"].map(lambda values: np.asarray(values, dtype="float32")))
    except Exception:
        return {"embedding_pca_rows": 0, "embedding_pca_error": "invalid_embedding_vectors"}
    if matrix.ndim != 2 or matrix.shape[0] < 3 or matrix.shape[1] < 2:
        return {"embedding_pca_rows": int(matrix.shape[0]) if matrix.ndim == 2 else 0}
    matrix = matrix - matrix.mean(axis=0, keepdims=True)
    u, singular_values, _ = np.linalg.svd(matrix, full_matrices=False)
    coords = u[:, :2] * singular_values[:2]
    out = embeddings[[col for col in ["cik", "accession", "form", "filing_date"] if col in embeddings.columns]].copy()
    out["pc1"] = coords[:, 0]
    out["pc2"] = coords[:, 1]
    out["filing_year"] = pd.to_datetime(out.get("filing_date"), errors="coerce").dt.year
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "filing_embedding_pca_sample.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 6.2), constrained_layout=True)
    colors = out["filing_year"].fillna(out["filing_year"].median()).to_numpy()
    scatter = ax.scatter(out["pc1"], out["pc2"], c=colors, s=8, alpha=0.45, cmap="viridis")
    ax.set_title("Item 1A Filing Embedding PCA Sample")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(alpha=0.2)
    fig.colorbar(scatter, ax=ax, label="Filing year", shrink=0.86)
    _save_png_copies(fig, [fig_dir / "filing_embedding_pca.png", public_fig_dir / "filing_embedding_pca.png"])
    plt.close(fig)
    total_variance = float(np.sum(singular_values**2))
    explained = (
        (singular_values[:2] ** 2) / total_variance if total_variance > 0 else np.zeros(2)
    )
    return {
        "embedding_pca_rows": int(len(out)),
        "embedding_pca_variance_pc1": float(explained[0]) if len(explained) else None,
        "embedding_pca_variance_pc2": float(explained[1]) if len(explained) > 1 else None,
    }


def _topic_year_heatmap(
    panel: pd.DataFrame,
    topic_cols: list[str],
    fig_dir: Path,
    public_fig_dir: Path,
) -> dict[str, Any]:
    if not topic_cols or "date" not in panel.columns:
        return {"topic_year_heatmap_topics": 0}
    work = panel.copy()
    work["year"] = pd.to_datetime(work["date"], errors="coerce").dt.year
    heat = work.groupby("year")[topic_cols].mean().dropna(how="all")
    if heat.empty:
        return {"topic_year_heatmap_topics": 0}
    topic_order = heat.mean().sort_values(ascending=False).index[: min(12, len(topic_cols))]
    heat = heat[topic_order].T
    cmap = LinearSegmentedColormap.from_list("sec_topic_heat", ["#eef2f1", "#76a5a8", "#233b56"])
    fig, ax = plt.subplots(
        figsize=(max(12.5, 0.55 * len(heat.columns) + 3.5), max(5.0, 0.48 * len(heat.index) + 1.2)),
        constrained_layout=True,
    )
    image = ax.imshow(heat.to_numpy(), aspect="auto", cmap=cmap)
    ax.set_title("Average Active Topic Exposure by Filing Year")
    ax.set_xlabel("Year")
    ax.set_ylabel("Topic")
    ax.set_xticks(range(len(heat.columns)))
    ax.set_xticklabels([str(int(year)) for year in heat.columns], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(heat.index)))
    ax.set_yticklabels([_wrapped_label(topic, width=16) for topic in heat.index], fontsize=8)
    fig.colorbar(image, ax=ax, label="Mean exposure", shrink=0.88)
    _save_png_copies(fig, [fig_dir / "topic_year_heatmap.png", public_fig_dir / "topic_year_heatmap.png"])
    plt.close(fig)
    return {
        "topic_year_heatmap_topics": int(len(heat.index)),
        "topic_year_heatmap_years": int(len(heat.columns)),
    }


def _sample_coverage_figure(
    panel: pd.DataFrame,
    topic_cols: list[str],
    out_dir: Path,
    fig_dir: Path,
    public_fig_dir: Path,
) -> dict[str, Any]:
    if "date" not in panel.columns:
        return {"sample_coverage_years": 0}
    work = panel.copy()
    work["year"] = pd.to_datetime(work["date"], errors="coerce").dt.year
    work = work.dropna(subset=["year"])
    if work.empty:
        return {"sample_coverage_years": 0}
    active = (
        work[topic_cols].notna().any(axis=1)
        if topic_cols
        else pd.Series(False, index=work.index)
    )
    summary = (
        work.assign(active_topic_exposure=active)
        .groupby("year")
        .agg(
            panel_rows=("permno", "size"),
            active_exposure_rows=("active_topic_exposure", "sum"),
            permnos=("permno", "nunique"),
        )
        .reset_index()
        .sort_values("year")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "sample_coverage_by_year.csv", index=False)
    fig, ax1 = plt.subplots(figsize=(11.5, 5.8), constrained_layout=True)
    ax1.bar(
        summary["year"].astype(int).astype(str),
        summary["active_exposure_rows"],
        color="#4f7f83",
        alpha=0.85,
        label="Active exposure rows",
    )
    ax1.set_ylabel("Firm-month rows")
    ax1.set_xlabel("Year")
    ax1.tick_params(axis="x", rotation=45)
    ax2 = ax1.twinx()
    ax2.plot(
        summary["year"].astype(int).astype(str),
        summary["permnos"],
        color="#8f3f2f",
        marker="o",
        linewidth=1.8,
        label="Unique PERMNOs",
    )
    ax2.set_ylabel("Unique PERMNOs")
    ax1.set_title("Sample Coverage and Active Filing Exposure by Year")
    ax1.grid(axis="y", alpha=0.25)
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=2,
        frameon=False,
    )
    _save_png_copies(fig, [fig_dir / "sample_coverage_by_year.png", public_fig_dir / "sample_coverage_by_year.png"])
    plt.close(fig)
    return {
        "sample_coverage_years": int(len(summary)),
        "sample_coverage_rows": int(summary["panel_rows"].sum()),
        "sample_coverage_active_rows": int(summary["active_exposure_rows"].sum()),
    }


def _industry_topic_heatmap(
    panel: pd.DataFrame,
    topic_cols: list[str],
    out_dir: Path,
    fig_dir: Path,
    public_fig_dir: Path,
) -> dict[str, Any]:
    industry_col = next((col for col in ["sic", "siccd"] if col in panel.columns), None)
    if not topic_cols or industry_col is None or "date" not in panel.columns:
        return {"industry_topic_rows": 0}
    work = panel[["date", industry_col, *topic_cols]].copy()
    work["year"] = pd.to_datetime(work["date"], errors="coerce").dt.year
    work["industry2"] = work[industry_col].astype(str).str.extract(r"(\d{2})")[0]
    work = work.dropna(subset=["year", "industry2"])
    if work.empty:
        return {"industry_topic_rows": 0}
    melted = work.melt(
        id_vars=["year", "industry2"],
        value_vars=topic_cols,
        var_name="topic",
        value_name="exposure",
    ).dropna(subset=["exposure"])
    if melted.empty:
        return {"industry_topic_rows": 0}
    summary = (
        melted.groupby(["year", "industry2", "topic"])["exposure"]
        .mean()
        .reset_index()
        .sort_values(["year", "industry2", "topic"])
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "topic_industry_year.csv", index=False)
    top_industries = (
        melted.groupby("industry2").size().sort_values(ascending=False).head(12).index.tolist()
    )
    top_topics = (
        melted.groupby("topic")["exposure"].mean().sort_values(ascending=False).head(10).index.tolist()
    )
    heat = (
        melted[melted["industry2"].isin(top_industries) & melted["topic"].isin(top_topics)]
        .groupby(["industry2", "topic"])["exposure"]
        .mean()
        .unstack("topic")
        .reindex(index=top_industries, columns=top_topics)
    )
    if heat.empty:
        return {"industry_topic_rows": int(len(summary)), "industry_topic_fig_rows": 0}
    cmap = LinearSegmentedColormap.from_list("industry_topic_heat", ["#f2f0ea", "#80a896", "#283f5f"])
    fig, ax = plt.subplots(
        figsize=(max(12.5, 0.72 * len(heat.columns) + 4.0), max(5.2, 0.48 * len(heat.index) + 1.2)),
        constrained_layout=True,
    )
    image = ax.imshow(heat.to_numpy(), aspect="auto", cmap=cmap)
    ax.set_title("Mean Topic Exposure by Two-Digit SIC Industry")
    ax.set_xlabel("Topic")
    ax.set_ylabel("Two-digit SIC")
    ax.set_xticks(range(len(heat.columns)))
    ax.set_xticklabels([_wrapped_label(topic, width=12) for topic in heat.columns], rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(heat.index)))
    ax.set_yticklabels([str(industry) for industry in heat.index], fontsize=8)
    fig.colorbar(image, ax=ax, label="Mean exposure", shrink=0.88)
    _save_png_copies(fig, [fig_dir / "industry_topic_heatmap.png", public_fig_dir / "industry_topic_heatmap.png"])
    plt.close(fig)
    return {
        "industry_topic_rows": int(len(summary)),
        "industry_topic_industries": int(summary["industry2"].nunique()),
        "industry_topic_topics": int(summary["topic"].nunique()),
    }


def _rolling_rank_ic_figure(
    panel: pd.DataFrame,
    topic_cols: list[str],
    target_col: str,
    out_dir: Path,
    fig_dir: Path,
    public_fig_dir: Path,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    if not topic_cols or target_col not in panel.columns:
        return {"rolling_rank_ic_months": 0}
    for date, group in panel.dropna(subset=[target_col]).groupby("date"):
        topic_ics = []
        for topic in topic_cols:
            g = group[[topic, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(g) < 50 or g[topic].nunique() < 5:
                continue
            topic_ics.append(float(g[topic].rank().corr(g[target_col].rank())))
        if topic_ics:
            rows.append({"date": date, "mean_rank_ic": float(np.nanmean(topic_ics)), "topics": len(topic_ics)})
    table = pd.DataFrame(rows).sort_values("date") if rows else pd.DataFrame()
    if table.empty:
        return {"rolling_rank_ic_months": 0}
    table["rolling_12m_mean_rank_ic"] = table["mean_rank_ic"].rolling(12, min_periods=6).mean()
    table.to_csv(out_dir / "rolling_rank_ic_mean.csv", index=False)
    fig, ax = plt.subplots(figsize=(10.5, 5.2), constrained_layout=True)
    ax.axhline(0, color="#404040", linewidth=0.8, alpha=0.6)
    ax.plot(table["date"], table["mean_rank_ic"], color="#9a9a9a", linewidth=0.8, alpha=0.55, label="Monthly mean")
    ax.plot(
        table["date"],
        table["rolling_12m_mean_rank_ic"],
        color="#2f6f73",
        linewidth=2.0,
        label="12-month rolling mean",
    )
    ax.set_title("Rolling Topic Rank Information Coefficient")
    ax.set_ylabel("Rank IC")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, frameon=False)
    _save_png_copies(fig, [fig_dir / "rolling_rank_ic.png", public_fig_dir / "rolling_rank_ic.png"])
    plt.close(fig)
    return {"rolling_rank_ic_months": int(len(table))}


def _topic_cooccurrence_figure(
    panel: pd.DataFrame,
    topic_cols: list[str],
    out_dir: Path,
    fig_dir: Path,
    public_fig_dir: Path,
) -> dict[str, Any]:
    if len(topic_cols) < 3:
        return {"topic_cooccurrence_topics": 0}
    values = panel[topic_cols].replace([np.inf, -np.inf], np.nan)
    means = values.mean().sort_values(ascending=False)
    selected = means.head(min(10, len(means))).index.tolist()
    corr = values[selected].corr().fillna(0)
    corr.to_csv(out_dir / "topic_cooccurrence_correlations.csv")
    n = len(selected)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    positions = {topic: (np.cos(angle), np.sin(angle)) for topic, angle in zip(selected, angles)}
    edges: list[tuple[str, str, float]] = []
    for i, topic_a in enumerate(selected):
        for topic_b in selected[i + 1 :]:
            weight = float(corr.loc[topic_a, topic_b])
            if weight > 0:
                edges.append((topic_a, topic_b, weight))
    edges = sorted(edges, key=lambda item: item[2], reverse=True)[: min(20, len(edges))]
    fig, ax = plt.subplots(figsize=(9.5, 9.5), constrained_layout=True)
    ax.set_title("Topic Co-Occurrence Network")
    for topic_a, topic_b, weight in edges:
        x1, y1 = positions[topic_a]
        x2, y2 = positions[topic_b]
        ax.plot([x1, x2], [y1, y2], color="#7f8f95", linewidth=0.6 + 3.2 * weight, alpha=0.35)
    sizes = 650 * (means[selected] / max(float(means[selected].max()), 1e-12)).clip(lower=0.15)
    for topic, size in sizes.items():
        x, y = positions[topic]
        ax.scatter([x], [y], s=float(size), color="#2f6f73", edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(
            x * 1.32,
            y * 1.32,
            _wrapped_label(topic, width=12),
            ha="center",
            va="center",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.82},
        )
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.55, 1.55)
    _save_png_copies(fig, [fig_dir / "topic_cooccurrence_network.png", public_fig_dir / "topic_cooccurrence_network.png"])
    plt.close(fig)
    return {"topic_cooccurrence_topics": int(n), "topic_cooccurrence_edges": int(len(edges))}


def _data_to_signal_diagram(fig_dir: Path, public_fig_dir: Path) -> dict[str, Any]:
    lane_centers = {"Text": 0.78, "Market": 0.52, "Macro": 0.26}
    box_h = 0.135
    source_x, source_w = 0.09, 0.17
    signal_x, signal_w = 0.35, 0.19
    panel_x, panel_y, panel_w, panel_h = 0.65, 0.19, 0.13, 0.68
    output_x, output_y, output_w, output_h = 0.84, 0.34, 0.13, 0.36
    source_boxes = [
        ("Text", "SEC Item 1A\n10-K / 10-Q"),
        ("Market", "WRDS\nCRSP / CCM\nCompustat"),
        ("Macro", "Real-Time Macro\nFRED / ALFRED\nBLS / BEA / EIA"),
    ]
    signal_boxes = [
        ("Text", "Parser +\nRisk Text"),
        ("Market", "Returns,\nLinks, Controls"),
        ("Macro", "Release\nShock Series"),
    ]
    fig, ax = plt.subplots(figsize=(12.5, 5.1), constrained_layout=True)
    ax.set_axis_off()

    def add_box(label: str, x: float, y: float, w: float, h: float, facecolor: str) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            linewidth=1.1,
            edgecolor="#314452",
            facecolor=facecolor,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9.2, color="#1d2b34")

    def add_arrow(start: tuple[float, float], end: tuple[float, float]) -> None:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.25,
                color="#4e7478",
                connectionstyle="arc3,rad=0.0",
            )
        )

    for lane, label in source_boxes:
        center = lane_centers[lane]
        ax.text(0.035, center, lane, ha="right", va="center", fontsize=8.8, color="#53636b")
        add_box(label, source_x, center - box_h / 2, source_w, box_h, "#f6f1e6")
    for lane, label in signal_boxes:
        center = lane_centers[lane]
        add_box(label, signal_x, center - box_h / 2, signal_w, box_h, "#edf4f3")
        add_arrow((source_x + source_w + 0.018, center), (signal_x - 0.015, center))
        add_arrow((signal_x + signal_w + 0.018, center), (panel_x - 0.015, center))

    add_box("Point-in-Time\nFirm-Month\nPanel", panel_x, panel_y, panel_w, panel_h, "#eef2f7")
    add_box("Pricing Tests\nEvent Windows\nGPU ML\nFigures", output_x, output_y, output_w, output_h, "#f3f0f7")
    add_arrow((panel_x + panel_w + 0.018, 0.52), (output_x - 0.015, 0.52))

    for x, label in [
        (source_x + source_w / 2, "Source"),
        (signal_x + signal_w / 2, "Signal Build"),
        (panel_x + panel_w / 2, "Panel"),
        (output_x + output_w / 2, "Outputs"),
    ]:
        ax.text(x, 0.91, label, ha="center", va="center", fontsize=9.5, color="#53636b")
    ax.text(0.5, 0.965, "Disclosure-to-Signal Research Pipeline", ha="center", va="center", fontsize=14)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _save_png_copies(fig, [fig_dir / "data_to_signal_pipeline.png", public_fig_dir / "data_to_signal_pipeline.png"])
    plt.close(fig)
    return {"data_to_signal_diagram": 1}


def _lightgbm_importance_figure(
    importance: pd.DataFrame,
    fig_dir: Path,
    public_fig_dir: Path,
) -> dict[str, Any]:
    if importance.empty or not {"feature", "importance"}.issubset(importance.columns):
        return {"lightgbm_importance_features": 0}
    top = importance.sort_values("importance", ascending=False).head(20).sort_values("importance")
    fig, ax = plt.subplots(figsize=(10.5, max(5.0, 0.38 * len(top) + 1.2)), constrained_layout=True)
    ax.barh([_wrapped_label(feature, width=28) for feature in top["feature"]], top["importance"], color="#385f71")
    ax.set_title("LightGBM Predictive Feature Importance")
    ax.set_xlabel("Split importance")
    ax.grid(axis="x", alpha=0.25)
    ax.tick_params(axis="y", labelsize=8)
    _save_png_copies(fig, [fig_dir / "lightgbm_feature_importance.png", public_fig_dir / "lightgbm_feature_importance.png"])
    plt.close(fig)
    return {"lightgbm_importance_features": int(len(top))}


def _econometrics_and_figures(root: Path) -> dict[str, Any]:
    panel_path = root / "data" / "panel" / "monthly_panel.parquet"
    if not panel_path.exists():
        return {}
    panel = pd.read_parquet(panel_path)
    if panel.empty:
        return {}
    topic_cols = _topic_columns(panel)
    if not topic_cols or "ret_fwd_1m" not in panel.columns:
        return {}
    target_col = (
        "ret_fwd_excess_1m"
        if "ret_fwd_excess_1m" in panel.columns and panel["ret_fwd_excess_1m"].notna().any()
        else "ret_fwd_1m"
    )
    panel["date"] = pd.to_datetime(panel["date"], errors="coerce")
    if "market_equity" in panel.columns:
        panel["log_me"] = np.log(panel["market_equity"].where(panel["market_equity"] > 0))
    else:
        panel["log_me"] = np.nan
    delta_cols = [f"d_{col}" for col in topic_cols[:8] if f"d_{col}" in panel.columns]
    control_cols = [
        col
        for col in [
            "log_me",
            "book_to_market",
            "profitability",
            "investment",
            "leverage",
            "momentum_12_2",
            "turnover",
            "amihud_illiq",
        ]
        if col in panel.columns
    ]
    xcols = topic_cols[:8] + delta_cols + control_cols
    reg_rows: list[dict[str, Any]] = []
    for date, group in panel.dropna(subset=[target_col]).groupby("date"):
        g = group[[target_col, *xcols]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(g) < max(50, len(xcols) + 5):
            continue
        x = np.column_stack([np.ones(len(g)), g[xcols].to_numpy(float)])
        y = g[target_col].to_numpy(float)
        try:
            beta = np.linalg.lstsq(x, y, rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        reg_rows.append({"date": date, "const": beta[0], **dict(zip(xcols, beta[1:]))})
    regs = pd.DataFrame(reg_rows)
    out_dir = root / "artifacts" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not regs.empty:
        regs.to_parquet(out_dir / "fama_macbeth_monthly_coefficients.parquet", index=False)
        summary = regs.drop(columns=["date"]).agg(["mean", "std", "count"]).T.reset_index()
        summary["t_stat_naive"] = summary["mean"] / (summary["std"] / np.sqrt(summary["count"]))
        summary.to_csv(out_dir / "fama_macbeth_summary.csv", index=False)
    else:
        summary = pd.DataFrame()

    fig_dir = root / "artifacts" / "figures"
    public_fig_dir = root / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    public_fig_dir.mkdir(parents=True, exist_ok=True)
    agg = panel.groupby(panel["date"].dt.to_period("M"))[topic_cols].mean().reset_index()
    agg["date"] = agg["date"].dt.to_timestamp()
    fig, ax = plt.subplots(figsize=(11.5, 6.2), constrained_layout=True)
    for col in topic_cols[:8]:
        ax.plot(agg["date"], agg[col], label=_pretty_label(col))
    ax.set_title("Aggregate Item 1A Topic Exposures")
    ax.set_ylabel("Mean active exposure")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False)
    ax.grid(alpha=0.25)
    _save_png_copies(fig, [fig_dir / "aggregate_topic_exposures.png", public_fig_dir / "aggregate_topic_exposures.png"])
    plt.close(fig)

    ls_rows = []
    lead = topic_cols[0]
    for date, group in panel.dropna(subset=[lead, target_col]).groupby("date"):
        if group[lead].nunique() < 5 or len(group) < 50:
            continue
        try:
            q = pd.qcut(group[lead], 5, labels=False, duplicates="drop")
        except ValueError:
            continue
        tmp = group.assign(bucket=q)
        high = tmp.loc[tmp["bucket"] == tmp["bucket"].max(), target_col].mean()
        low = tmp.loc[tmp["bucket"] == tmp["bucket"].min(), target_col].mean()
        ls_rows.append({"date": date, "long_short": high - low})
    ls = pd.DataFrame(ls_rows).sort_values("date")
    if not ls.empty:
        ls["cum"] = (1 + ls["long_short"].fillna(0)).cumprod() - 1
        ls.to_csv(out_dir / f"{lead}_long_short_returns.csv", index=False)
        fig, ax = plt.subplots(figsize=(10.5, 5.2), constrained_layout=True)
        ax.plot(ls["date"], ls["cum"], color="#8f3f2f")
        ax.set_title(f"{_pretty_label(lead)} Exposure Long-Short Portfolio")
        ax.set_ylabel("Cumulative return")
        ax.grid(alpha=0.25)
        _save_png_copies(fig, [fig_dir / f"{lead}_long_short.png", public_fig_dir / f"{lead}_long_short.png"])
        plt.close(fig)

    metrics: dict[str, Any] = {
        "regression_months": int(len(regs)),
        "topic_columns": topic_cols,
        "return_target": target_col,
        "return_horizons": [
            col
            for col in ["ret_fwd_1m", "ret_fwd_3m", "ret_fwd_excess_1m", "ret_fwd_excess_3m"]
            if col in panel.columns
        ],
        "control_columns": control_cols,
    }
    metrics.update(_sample_and_topic_validation_tables(panel, topic_cols, out_dir))
    metrics.update(_sample_coverage_figure(panel, topic_cols, out_dir, fig_dir, public_fig_dir))
    metrics.update(_topic_year_heatmap(panel, topic_cols, fig_dir, public_fig_dir))
    metrics.update(_industry_topic_heatmap(panel, topic_cols, out_dir, fig_dir, public_fig_dir))
    metrics.update(_embedding_pca_figure(root, out_dir, fig_dir, public_fig_dir))
    metrics.update(_rolling_rank_ic_figure(panel, topic_cols, target_col, out_dir, fig_dir, public_fig_dir))
    metrics.update(_rank_ic_table(panel, topic_cols, out_dir, target_col))
    metrics.update(_decile_spread_table(panel, topic_cols, out_dir, fig_dir, public_fig_dir, target_col))
    metrics.update(_topic_cooccurrence_figure(panel, topic_cols, out_dir, fig_dir, public_fig_dir))
    metrics.update(_data_to_signal_diagram(fig_dir, public_fig_dir))
    target_col_3m = (
        "ret_fwd_excess_3m"
        if "ret_fwd_excess_3m" in panel.columns and panel["ret_fwd_excess_3m"].notna().any()
        else "ret_fwd_3m"
    )
    if target_col_3m in panel.columns and panel[target_col_3m].notna().any():
        metrics["return_target_3m"] = target_col_3m
        metrics.update(
            {
                f"ret3m_{key}": value
                for key, value in _rank_ic_table(
                    panel, topic_cols, out_dir, target_col_3m, label="ret3m"
                ).items()
            }
        )
        metrics.update(
            {
                f"ret3m_{key}": value
                for key, value in _decile_spread_table(
                    panel,
                    topic_cols,
                    out_dir,
                    fig_dir,
                    public_fig_dir,
                    target_col_3m,
                    label="ret3m",
                ).items()
            }
        )
    metrics.update(_factor_adjusted_long_short(root, ls, out_dir, lead))
    metrics.update(
        _topic_managed_factor_discovery(
            panel,
            topic_cols,
            out_dir,
            fig_dir,
            public_fig_dir,
            target_col,
        )
    )
    metrics.update(_event_month_response(root, panel, topic_cols, out_dir))
    metrics.update(_daily_event_study_tables(root, out_dir, fig_dir, public_fig_dir))
    metrics.update(_placebo_timing_tests(panel, topic_cols, out_dir, target_col))
    metrics.update(_heterogeneity_spread_tests(panel, topic_cols, out_dir, target_col))
    metrics.update(_macro_conditioned_topic_spreads(root, panel, topic_cols, out_dir, target_col))
    metrics.update(_robustness_summary(panel, topic_cols, out_dir, target_col))
    try:
        from sklearn.linear_model import ElasticNetCV
        from sklearn.metrics import r2_score
        from sklearn.model_selection import TimeSeriesSplit

        model_frame = (
            panel[["date", target_col, *xcols]]
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
            .sort_values("date")
        )
        if len(model_frame) > 500:
            if len(model_frame) > 500_000:
                model_frame = model_frame.sample(500_000, random_state=1378).sort_values("date")
            split = int(len(model_frame) * 0.8)
            train = model_frame.iloc[:split]
            test = model_frame.iloc[split:]
            model = ElasticNetCV(
                l1_ratio=[0.1, 0.5, 0.9],
                alphas=20,
                cv=TimeSeriesSplit(n_splits=3),
                max_iter=5000,
                n_jobs=1,
            )
            model.fit(train[xcols], train[target_col])
            pred = model.predict(test[xcols])
            metrics["elastic_net_oos_r2"] = float(r2_score(test[target_col], pred))
            metrics["elastic_net_rows"] = int(len(model_frame))
    except Exception as exc:
        metrics["elastic_net_error"] = type(exc).__name__

    try:
        from lightgbm import LGBMRegressor
        from sklearn.metrics import r2_score

        lgb_frame = panel[["date", target_col, *xcols]].copy()
        for col in [target_col, *xcols]:
            lgb_frame[col] = pd.to_numeric(lgb_frame[col], errors="coerce")
        lgb_frame = lgb_frame.replace([np.inf, -np.inf], np.nan).dropna().sort_values("date")
        if len(lgb_frame) > 500:
            if len(lgb_frame) > 750_000:
                lgb_frame = lgb_frame.sample(750_000, random_state=1378).sort_values("date")
            split = int(len(lgb_frame) * 0.8)
            train = lgb_frame.iloc[:split]
            test = lgb_frame.iloc[split:]
            x_train = train[xcols].to_numpy(np.float32)
            y_train = train[target_col].to_numpy(np.float32)
            x_test = test[xcols].to_numpy(np.float32)
            y_test = test[target_col].to_numpy(np.float32)
            lgbm = LGBMRegressor(
                objective="regression",
                n_estimators=300,
                learning_rate=0.03,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=1378,
                n_jobs=4,
                verbosity=-1,
            )
            lgbm.fit(x_train, y_train, feature_name=xcols)
            pred = lgbm.predict(x_test)
            metrics["lightgbm_oos_r2"] = float(r2_score(y_test, pred))
            metrics["lightgbm_rows"] = int(len(lgb_frame))
            importance = pd.DataFrame(
                {"feature": xcols, "importance": lgbm.feature_importances_.astype(float)}
            ).sort_values("importance", ascending=False)
            importance.to_csv(out_dir / "lightgbm_feature_importance.csv", index=False)
            metrics.update(_lightgbm_importance_figure(importance, fig_dir, public_fig_dir))
    except Exception as exc:
        metrics["lightgbm_error"] = type(exc).__name__
        metrics["lightgbm_error_message"] = str(exc)[:240]

    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(1378)
        gpu_frame = (
            panel[["date", target_col, *xcols]]
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
            .sort_values("date")
        )
        if len(gpu_frame) > 2_000_000:
            gpu_frame = gpu_frame.sample(2_000_000, random_state=1378).sort_values("date")
        split = int(len(gpu_frame) * 0.8)
        if split > 1_000 and len(gpu_frame) - split > 200:
            train = gpu_frame.iloc[:split]
            test = gpu_frame.iloc[split:]
            x_train = train[xcols].to_numpy(np.float32)
            y_train = train[target_col].to_numpy(np.float32).reshape(-1, 1)
            x_test = test[xcols].to_numpy(np.float32)
            y_test = test[target_col].to_numpy(np.float32)
            mean = x_train.mean(axis=0, keepdims=True)
            std = x_train.std(axis=0, keepdims=True)
            std[std == 0] = 1.0
            x_train = (x_train - mean) / std
            x_test = (x_test - mean) / std

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device.type == "cuda":
                torch.set_float32_matmul_precision("medium")
            model: nn.Module = nn.Sequential(
                nn.Linear(len(xcols), 64),
                nn.ReLU(),
                nn.Dropout(0.10),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
            cuda_devices = torch.cuda.device_count() if torch.cuda.is_available() else 0
            if cuda_devices > 1:
                model = nn.DataParallel(model)
            model.to(device)
            dataset = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
            loader = DataLoader(
                dataset,
                batch_size=16_384,
                shuffle=True,
                pin_memory=device.type == "cuda",
                num_workers=0,
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            loss_fn = nn.MSELoss()
            model.train()
            for _epoch in range(8):
                for xb, yb in loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    loss = loss_fn(model(xb), yb)
                    loss.backward()
                    optimizer.step()
            model.eval()
            preds: list[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, len(x_test), 131_072):
                    xb = torch.from_numpy(x_test[start : start + 131_072]).to(device)
                    preds.append(model(xb).detach().cpu().numpy().reshape(-1))
            pred = np.concatenate(preds) if preds else np.array([], dtype=np.float32)
            ss_res = float(np.square(y_test - pred).sum())
            ss_tot = float(np.square(y_test - y_test.mean()).sum())
            metrics.update(
                {
                    "torch_mlp_rows": int(len(gpu_frame)),
                    "torch_mlp_oos_r2": float(1.0 - ss_res / ss_tot) if ss_tot else None,
                    "torch_device": str(device),
                    "torch_cuda_devices": int(cuda_devices),
                    "torch_data_parallel": bool(cuda_devices > 1),
                }
            )
            model_dir = root / "artifacts" / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            state_model = model.module if isinstance(model, nn.DataParallel) else model
            torch.save(
                {
                    "state_dict": state_model.state_dict(),
                    "xcols": xcols,
                    "mean": mean.reshape(-1).tolist(),
                    "std": std.reshape(-1).tolist(),
                },
                model_dir / "torch_mlp_return_model.pt",
            )
    except Exception as exc:
        metrics["torch_mlp_error"] = type(exc).__name__

    metrics.update(_figure_quality_checks(root))
    write_manifest(root / "manifests" / "results" / "econometrics_figures.json", "success", **metrics)
    return metrics


def full(run_id: str) -> dict[str, Any]:
    settings = load_settings()
    ensure_project_dirs(settings.root)
    rdir = run_dir(run_id, settings.root)
    logger = setup_logging(rdir / "full.log")
    logger.info("full_start version=%s run_id=%s", __version__, run_id)

    schema_path, schema_manifest = _schema_paths(settings.root)
    if not schema_path.exists():
        discover_schema(schema_path, schema_manifest)
    schema = _load_schema(settings.root)

    start_year = int(settings.sample_start[:4])
    end_year = int(settings.sample_end[:4])
    summary: dict[str, Any] = {"run_id": run_id, "start_year": start_year, "end_year": end_year}

    logger.info("pull_crsp_monthly")
    summary["crsp_monthly_rows_by_year"] = _yearly_wrds_pull(
        root=settings.root,
        schema=schema,
        label="crsp_monthly",
        date_col="date",
        desired_cols=[
            "permno",
            "permco",
            "date",
            "ret",
            "retx",
            "dlret",
            "prc",
            "shrout",
            "vol",
            "cfacpr",
            "cfacshr",
        ],
        start_year=start_year,
        end_year=end_year,
    )
    logger.info("pull_crsp_names")
    summary["crsp_names_rows"] = _single_wrds_table_pull(
        root=settings.root,
        schema=schema,
        label="crsp_names",
        desired_cols=[
            "permno",
            "namedt",
            "nameendt",
            "shrcd",
            "exchcd",
            "siccd",
            "ncusip",
            "ticker",
            "comnam",
        ],
    )

    logger.info("pull_compustat_funda")
    summary["comp_funda_rows_by_year"] = _yearly_wrds_pull(
        root=settings.root,
        schema=schema,
        label="comp_funda",
        date_col="datadate",
        desired_cols=[
            "gvkey",
            "datadate",
            "fyear",
            "fyr",
            "at",
            "sale",
            "ceq",
            "seq",
            "txditc",
            "pstkrv",
            "pstkl",
            "pstk",
            "ib",
            "oancf",
            "capx",
            "lt",
            "dltt",
            "dlc",
            "csho",
            "prcc_f",
            "sic",
            "cik",
        ],
        start_year=start_year,
        end_year=end_year,
    )

    logger.info("pull_comp_company_universe")
    universe = _comp_company_universe(settings.root, schema)
    logger.info("pull_ccm_link")
    summary["ccm_link_rows"] = _single_wrds_table_pull(
        root=settings.root,
        schema=schema,
        label="ccm_link",
        desired_cols=["gvkey", "lpermno", "lpermco", "linkdt", "linkenddt", "linktype", "linkprim"],
    )
    ciks = _linked_cik_universe(settings.root)
    if not ciks:
        ciks = universe["cik"].dropna().astype(str).str.zfill(10).drop_duplicates().tolist()
    delay = float(settings.data["runtime"]["sec_min_delay_seconds"])
    logger.info("pull_sec_metadata ciks=%s", len(ciks))
    summary["sec_metadata_rows"] = _sec_metadata_pull(
        settings.root, ciks, settings.sample_start, settings.sample_end, delay, include_historical=True
    )

    logger.info("pull_sec_item1a")
    summary["sec_item1a_rows_by_year"] = _sec_item1a_pull(
        settings.root,
        delay,
        workers=int(settings.data["runtime"].get("sec_doc_workers", 4)),
    )

    logger.info("build_topic_exposures")
    summary["topic_score_rows_by_year"] = _topic_exposure_build(
        settings.root,
        settings.taxonomy,
        workers=int(settings.data["runtime"].get("topic_workers", 1)),
        method=str(settings.data["runtime"].get("topic_method", "embedding")),
        model_name=str(
            settings.data["runtime"].get(
                "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
            )
        ),
        max_sentences=int(settings.data["runtime"].get("embedding_max_sentences_per_filing", 32)),
        batch_size=int(settings.data["runtime"].get("embedding_batch_size", 512)),
    )

    macro_series = sorted(
        {
            sid
            for topic in settings.data.get("macro_series", {}).values()
            for sid in topic.get("fred", [])
        }
    )
    logger.info("pull_fred_series n=%s", len(macro_series))
    fred_manifest = settings.root / "manifests" / "macro" / "fred_observations.json"
    try:
        summary["fred_rows"] = fetch_fred_series(
            macro_series,
            settings.sample_start,
            settings.sample_end,
            settings.root / "data" / "macro" / "fred_observations.parquet",
            fred_manifest,
        )
    except Exception as exc:
        logger.warning("pull_fred_series_failed type=%s", type(exc).__name__)
        write_manifest(fred_manifest, "failed", error_type=type(exc).__name__, error=str(exc)[:240])
        summary["fred_rows"] = 0
        summary["fred_error"] = type(exc).__name__
    logger.info("pull_alfred_vintages n=%s", len(macro_series))
    alfred_manifest = settings.root / "manifests" / "macro" / "alfred_observations.json"
    try:
        summary["alfred_rows"] = fetch_alfred_series_vintages(
            macro_series,
            settings.sample_start,
            settings.sample_end,
            settings.root / "data" / "macro" / "alfred_observations.parquet",
            alfred_manifest,
        )
    except Exception as exc:
        logger.warning("pull_alfred_vintages_failed type=%s", type(exc).__name__)
        write_manifest(alfred_manifest, "failed", error_type=type(exc).__name__, error=str(exc)[:240])
        summary["alfred_rows"] = 0
        summary["alfred_error"] = type(exc).__name__
    bls_series = sorted(
        {
            sid
            for topic in settings.data.get("macro_series", {}).values()
            for sid in topic.get("bls", [])
        }
    )
    logger.info("pull_bls_series n=%s", len(bls_series))
    bls_manifest = settings.root / "manifests" / "macro" / "bls_observations.json"
    try:
        summary["bls_rows"] = fetch_bls_series(
            bls_series,
            start_year,
            end_year,
            settings.root / "data" / "macro" / "bls_observations.parquet",
            bls_manifest,
        )
    except Exception as exc:
        logger.warning("pull_bls_series_failed type=%s", type(exc).__name__)
        write_manifest(bls_manifest, "failed", error_type=type(exc).__name__, error=str(exc)[:240])
        summary["bls_rows"] = 0
        summary["bls_error"] = type(exc).__name__
    logger.info("pull_bea_nipa_gdp")
    bea_manifest = settings.root / "manifests" / "macro" / "bea_nipa_gdp.json"
    try:
        summary["bea_rows"] = fetch_bea_nipa_gdp(
            start_year,
            end_year,
            settings.root / "data" / "macro" / "bea_nipa_gdp.parquet",
            bea_manifest,
        )
    except Exception as exc:
        logger.warning("pull_bea_nipa_gdp_failed type=%s", type(exc).__name__)
        write_manifest(bea_manifest, "failed", error_type=type(exc).__name__, error=str(exc)[:240])
        summary["bea_rows"] = 0
        summary["bea_error"] = type(exc).__name__
    logger.info("pull_eia_retail_energy_price")
    eia_manifest = settings.root / "manifests" / "macro" / "eia_observations.json"
    try:
        summary["eia_rows"] = fetch_eia_retail_energy_price(
            settings.sample_start,
            settings.sample_end,
            settings.root / "data" / "macro" / "eia_observations.parquet",
            eia_manifest,
        )
    except Exception as exc:
        logger.warning("pull_eia_retail_energy_price_failed type=%s", type(exc).__name__)
        write_manifest(eia_manifest, "failed", error_type=type(exc).__name__, error=str(exc)[:240])
        summary["eia_rows"] = 0
        summary["eia_error"] = type(exc).__name__
    logger.info("build_macro_shocks")
    summary["macro_shock_rows"] = build_macro_shocks(
        settings.root,
        settings.root / "manifests" / "macro" / "macro_shocks.json",
    )
    daily_event_pre_days = int(settings.data["runtime"].get("daily_event_pre_days", 5))
    daily_event_post_days = int(settings.data["runtime"].get("daily_event_post_days", 60))
    daily_event_threshold = float(settings.data["runtime"].get("daily_event_z_threshold", 2.0))
    daily_event_max_events = settings.data["runtime"].get("daily_event_max_events_per_topic", 40)
    daily_event_max_events = int(daily_event_max_events) if daily_event_max_events else None
    logger.info("pull_crsp_daily_event_windows")
    summary["crsp_daily_event_rows_by_year"] = _pull_crsp_daily_event_windows(
        settings.root,
        schema,
        pre_days=daily_event_pre_days,
        post_days=daily_event_post_days,
        event_threshold=daily_event_threshold,
        max_events_per_topic=daily_event_max_events,
    )

    logger.info("pull_french_factors")
    summary["french_factor_rows"] = fetch_french_factors(
        settings.sample_start,
        settings.sample_end,
        settings.root / "data" / "factors" / "french_factors_monthly.parquet",
        settings.root / "manifests" / "factors" / "french_factors_monthly.json",
    )

    logger.info("build_monthly_panel")
    summary["monthly_panel_rows"] = _build_monthly_panel(settings.root)
    logger.info("build_daily_event_panel")
    summary["daily_event_panel_rows"] = _build_daily_event_panel(
        settings.root,
        pre_days=daily_event_pre_days,
        post_days=daily_event_post_days,
        event_threshold=daily_event_threshold,
        max_events_per_topic=daily_event_max_events,
    )

    logger.info("econometrics_and_figures")
    summary["results"] = _econometrics_and_figures(settings.root)

    write_manifest(rdir / "full_manifest.json", "success", **summary)
    logger.info("full_complete run_id=%s", run_id)
    return summary


def audit_public() -> list[tuple[str, int, str]]:
    root = load_settings().root
    findings = scan_tracked_files(root)
    manifest = root / "manifests" / "public_audit.json"
    write_manifest(manifest, "success" if not findings else "failed", findings=findings)
    return findings


def git_init_if_needed(root: Path) -> None:
    if (root / ".git").exists():
        return
    subprocess.run(["git", "init"], cwd=root, check=True)
