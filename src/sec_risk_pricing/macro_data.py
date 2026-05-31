from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from .config import load_dotenv
from .manifest import read_json, write_manifest


def _get_json(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    timeout: int = 30,
    retries: int = 4,
) -> dict[str, Any]:
    retry_statuses = {429, 500, 502, 503, 504}
    last_status: int | None = None
    for attempt in range(retries + 1):
        response = requests.get(url, params=params, timeout=timeout)
        last_status = response.status_code
        if response.status_code not in retry_statuses:
            break
        if attempt < retries:
            time.sleep(min(60.0, 2.0 * (attempt + 1)))
            continue
        break
    if not response.ok:
        raise RuntimeError(f"HTTP {last_status} from {url}")
    return response.json()


def _bea_api_error(payload: dict[str, Any]) -> dict[str, Any] | None:
    api = payload.get("BEAAPI", {})
    if api.get("Error"):
        return api["Error"]
    results = api.get("Results", {})
    if isinstance(results, dict) and results.get("Error"):
        return results["Error"]
    return None


def _safe_series_id(series_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", series_id)


def api_smoke(manifest_path: Path) -> dict[str, Any]:
    load_dotenv()
    checks: dict[str, Any] = {}
    timeout = 30

    try:
        fred_key = os.environ.get("FRED_API_KEY")
        if fred_key:
            payload = _get_json(
                "https://api.stlouisfed.org/fred/series/observations",
                params={
                    "series_id": "CPIAUCSL",
                    "api_key": fred_key,
                    "file_type": "json",
                    "observation_start": "2020-01-01",
                    "observation_end": "2020-02-01",
                },
                timeout=timeout,
            )
            checks["fred"] = {"ok": True, "observations": len(payload.get("observations", []))}
        else:
            checks["fred"] = {"ok": False, "reason": "missing_key"}
    except Exception as exc:
        checks["fred"] = {"ok": False, "error_type": type(exc).__name__}

    try:
        bls_key = os.environ.get("BLS_API_KEY")
        body = {"seriesid": ["LNS14000000"], "startyear": "2020", "endyear": "2020"}
        if bls_key:
            body["registrationkey"] = bls_key
        response = requests.post(
            "https://api.bls.gov/publicAPI/v2/timeseries/data/",
            json=body,
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        checks["bls"] = {"ok": payload.get("status") == "REQUEST_SUCCEEDED"}
    except Exception as exc:
        checks["bls"] = {"ok": False, "error_type": type(exc).__name__}

    try:
        bea_key = os.environ.get("BEA_API_USER_ID")
        if bea_key:
            payload = _get_json(
                "https://apps.bea.gov/api/data",
                params={
                    "UserID": bea_key,
                    "method": "GETDATA",
                    "DataSetName": "NIPA",
                    "TableName": "T10101",
                    "LineNumber": "1",
                    "Frequency": "Q",
                    "Year": "2020",
                    "ResultFormat": "JSON",
                },
                timeout=timeout,
            )
            if _bea_api_error(payload):
                checks["bea"] = {"ok": False, "error_type": "BEAAPIError"}
            else:
                rows = payload.get("BEAAPI", {}).get("Results", {}).get("Data", [])
                rows = [row for row in rows if str(row.get("LineNumber")) == "1"]
                checks["bea"] = {"ok": True, "rows": len(rows)}
        else:
            checks["bea"] = {"ok": False, "reason": "missing_key"}
    except Exception as exc:
        checks["bea"] = {"ok": False, "error_type": type(exc).__name__}

    try:
        eia_key = os.environ.get("EIA_API_KEY")
        if eia_key:
            payload = _get_json(
                "https://api.eia.gov/v2/electricity/retail-sales/data/",
                params={
                    "api_key": eia_key,
                    "frequency": "monthly",
                    "data[0]": "price",
                    "facets[stateid][]": "US",
                    "start": "2020-01",
                    "end": "2020-01",
                    "offset": 0,
                    "length": 1,
                },
                timeout=timeout,
            )
            rows = payload.get("response", {}).get("total", 0)
            checks["eia"] = {"ok": True, "rows": rows}
        else:
            checks["eia"] = {"ok": False, "reason": "missing_key"}
    except Exception as exc:
        checks["eia"] = {"ok": False, "error_type": type(exc).__name__}

    status = "success" if all(v.get("ok") for v in checks.values()) else "partial"
    write_manifest(manifest_path, status, checks=checks)
    return checks


def fetch_fred_series(series: list[str], start: str, end: str, out_path: Path, manifest_path: Path) -> int:
    load_dotenv()
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY is required for FRED pulls")
    existing = read_json(manifest_path)
    if existing.get("status") == "success" and existing.get("series") == series and out_path.exists():
        return int(existing.get("rows", 0))

    cache_dir = out_path.parent / "fred_series"
    manifest_dir = manifest_path.parent / "fred_series"
    frames: list[pd.DataFrame] = []
    failed_series: list[str] = []
    for sid in series:
        part_name = f"{_safe_series_id(sid)}.parquet"
        part_path = cache_dir / part_name
        part_manifest = manifest_dir / f"{_safe_series_id(sid)}.json"
        part_status = read_json(part_manifest)
        if part_status.get("status") == "success" and part_path.exists():
            try:
                frames.append(pd.read_parquet(part_path))
                continue
            except Exception:
                pass
        try:
            payload = _get_json(
                "https://api.stlouisfed.org/fred/series/observations",
                params={
                    "series_id": sid,
                    "api_key": key,
                    "file_type": "json",
                    "observation_start": start,
                    "observation_end": end,
                },
                retries=6,
            )
            frame = pd.DataFrame(payload.get("observations", []))
        except Exception as exc:
            failed_series.append(sid)
            write_manifest(
                part_manifest,
                "failed",
                series_id=sid,
                error_type=type(exc).__name__,
                error=str(exc)[:200],
            )
            time.sleep(1.0)
            continue
        if not frame.empty:
            frame["series_id"] = sid
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = part_path.with_suffix(part_path.suffix + ".tmp")
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, part_path)
        write_manifest(
            part_manifest,
            "success",
            rows=int(len(frame)),
            series_id=sid,
            output=str(part_path),
        )
        frames.append(frame)
        time.sleep(0.5)
    data = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    data.to_parquet(tmp, index=False)
    os.replace(tmp, out_path)
    status = "success" if not failed_series else ("partial" if not data.empty else "failed")
    write_manifest(
        manifest_path,
        status,
        rows=int(len(data)),
        series=series,
        failed_series=failed_series,
        output=str(out_path),
    )
    return int(len(data))


def fetch_alfred_series_vintages(
    series: list[str],
    start: str,
    end: str,
    out_path: Path,
    manifest_path: Path,
) -> int:
    load_dotenv()
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY is required for ALFRED pulls")
    existing = read_json(manifest_path)
    if (
        existing.get("status") == "success"
        and existing.get("series") == series
        and existing.get("realtime_start") == start
        and existing.get("realtime_end") == end
        and out_path.exists()
    ):
        return int(existing.get("rows", 0))

    cache_dir = out_path.parent / "alfred_series"
    manifest_dir = manifest_path.parent / "alfred_series"
    frames: list[pd.DataFrame] = []
    failed_series: list[str] = []
    for sid in series:
        part_name = f"{_safe_series_id(sid)}.parquet"
        part_path = cache_dir / part_name
        part_manifest = manifest_dir / f"{_safe_series_id(sid)}.json"
        part_status = read_json(part_manifest)
        if (
            part_status.get("status") == "success"
            and part_status.get("realtime_start") == start
            and part_status.get("realtime_end") == end
            and part_path.exists()
        ):
            try:
                frames.append(pd.read_parquet(part_path))
                continue
            except Exception:
                pass
        try:
            chunks: list[pd.DataFrame] = []
            offset = 0
            limit = 100_000
            while True:
                payload = _get_json(
                    "https://api.stlouisfed.org/fred/series/observations",
                    params={
                        "series_id": sid,
                        "api_key": key,
                        "file_type": "json",
                        "observation_start": start,
                        "observation_end": end,
                        "realtime_start": start,
                        "realtime_end": end,
                        "limit": limit,
                        "offset": offset,
                        "sort_order": "asc",
                    },
                    retries=6,
                )
                observations = payload.get("observations", [])
                if observations:
                    chunk = pd.DataFrame(observations)
                    chunk["series_id"] = sid
                    chunks.append(chunk)
                total = int(payload.get("count", offset + len(observations)) or 0)
                offset += len(observations)
                if not observations or offset >= total:
                    break
                time.sleep(0.25)
            frame = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
        except Exception as exc:
            failed_series.append(sid)
            write_manifest(
                part_manifest,
                "failed",
                series_id=sid,
                realtime_start=start,
                realtime_end=end,
                error_type=type(exc).__name__,
                error=str(exc)[:200],
            )
            time.sleep(1.0)
            continue
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = part_path.with_suffix(part_path.suffix + ".tmp")
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, part_path)
        write_manifest(
            part_manifest,
            "success",
            rows=int(len(frame)),
            series_id=sid,
            realtime_start=start,
            realtime_end=end,
            output=str(part_path),
        )
        frames.append(frame)
        time.sleep(0.5)
    data = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    data.to_parquet(tmp, index=False)
    os.replace(tmp, out_path)
    status = "success" if not failed_series else ("partial" if not data.empty else "failed")
    write_manifest(
        manifest_path,
        status,
        rows=int(len(data)),
        series=series,
        failed_series=failed_series,
        realtime_start=start,
        realtime_end=end,
        output=str(out_path),
        source="alfred_realtime_observations",
    )
    return int(len(data))


def fetch_bls_series(
    series: list[str],
    start_year: int,
    end_year: int,
    out_path: Path,
    manifest_path: Path,
) -> int:
    load_dotenv()
    if not series:
        write_manifest(manifest_path, "success", rows=0, series=series, output=str(out_path))
        return 0
    body: dict[str, Any] = {
        "seriesid": series,
        "startyear": str(start_year),
        "endyear": str(end_year),
    }
    key = os.environ.get("BLS_API_KEY")
    if key:
        body["registrationkey"] = key
    response = requests.post("https://api.bls.gov/publicAPI/v2/timeseries/data/", json=body, timeout=45)
    response.raise_for_status()
    payload = response.json()
    rows: list[dict[str, Any]] = []
    for item in payload.get("Results", {}).get("series", []):
        sid = item.get("seriesID")
        for obs in item.get("data", []):
            period = str(obs.get("period", ""))
            if not period.startswith("M") or period == "M13":
                continue
            rows.append(
                {
                    "series_id": sid,
                    "date": f"{obs.get('year')}-{period[1:]}-01",
                    "value": obs.get("value"),
                    "source": "bls",
                }
            )
    data = pd.DataFrame(rows)
    if not data.empty:
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data["value"] = pd.to_numeric(data["value"], errors="coerce")
        data = data.dropna(subset=["date"]).sort_values(["series_id", "date"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out_path, index=False)
    write_manifest(
        manifest_path,
        "success" if payload.get("status") == "REQUEST_SUCCEEDED" else "partial",
        rows=int(len(data)),
        series=series,
        output=str(out_path),
        api_status=payload.get("status"),
    )
    return int(len(data))


def fetch_bea_nipa_gdp(start_year: int, end_year: int, out_path: Path, manifest_path: Path) -> int:
    load_dotenv()
    key = os.environ.get("BEA_API_USER_ID")
    if not key:
        raise RuntimeError("BEA_API_USER_ID is required for BEA pulls")
    payload = _get_json(
        "https://apps.bea.gov/api/data",
        params={
            "UserID": key,
            "method": "GETDATA",
            "DataSetName": "NIPA",
            "TableName": "T10101",
            "LineNumber": "1",
            "Frequency": "Q",
            "Year": "X",
            "ResultFormat": "JSON",
        },
        timeout=45,
    )
    error = _bea_api_error(payload)
    if error:
        raise RuntimeError(
            f"BEA API error {error.get('APIErrorCode')}: {error.get('APIErrorDescription')}"
        )
    rows = payload.get("BEAAPI", {}).get("Results", {}).get("Data", [])
    data = pd.DataFrame(rows)
    if not data.empty:
        data = data.rename(columns={"TimePeriod": "period", "DataValue": "value"})
        if "LineNumber" in data.columns:
            data = data[data["LineNumber"].astype(str) == "1"].copy()
        data["year"] = pd.to_numeric(data["period"].astype(str).str[:4], errors="coerce")
        data = data[(data["year"] >= start_year) & (data["year"] <= end_year)].copy()
        data["series_id"] = "BEA_NIPA_T10101_L1_GDP"
        data["source"] = "bea"
        data["value"] = pd.to_numeric(
            data["value"].astype(str).str.replace(",", "", regex=False),
            errors="coerce",
        )
        data["date"] = pd.PeriodIndex(data["period"].astype(str), freq="Q").to_timestamp(how="end").normalize()
        data = data[["series_id", "period", "date", "year", "value", "source"]].sort_values("period")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out_path, index=False)
    write_manifest(manifest_path, "success", rows=int(len(data)), output=str(out_path))
    return int(len(data))


def fetch_eia_retail_energy_price(start: str, end: str, out_path: Path, manifest_path: Path) -> int:
    load_dotenv()
    key = os.environ.get("EIA_API_KEY")
    if not key:
        raise RuntimeError("EIA_API_KEY is required for EIA pulls")
    payload = _get_json(
        "https://api.eia.gov/v2/electricity/retail-sales/data/",
        params={
            "api_key": key,
            "frequency": "monthly",
            "data[0]": "price",
            "facets[stateid][]": "US",
            "start": start[:7],
            "end": end[:7],
            "offset": 0,
            "length": 5000,
        },
        timeout=45,
    )
    rows = payload.get("response", {}).get("data", [])
    data = pd.DataFrame(rows)
    if not data.empty:
        data["series_id"] = "EIA_ELECTRICITY_RETAIL_PRICE_US"
        data["source"] = "eia"
        data["date"] = pd.to_datetime(data["period"].astype(str) + "-01", errors="coerce")
        if "price" in data.columns:
            data["value"] = pd.to_numeric(data["price"], errors="coerce")
        data = data[["series_id", "date", "value", "source"]].dropna(subset=["date"]).sort_values("date")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out_path, index=False)
    write_manifest(manifest_path, "success", rows=int(len(data)), output=str(out_path))
    return int(len(data))


def _latest_alfred_realtime_values(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or not {"series_id", "date", "value", "realtime_start"}.issubset(
        frame.columns
    ):
        return pd.DataFrame()
    data = frame.copy()
    data = data.rename(columns={"date": "observation_date", "realtime_start": "date"})
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["observation_date"] = pd.to_datetime(data["observation_date"], errors="coerce")
    data["value"] = pd.to_numeric(data["value"].replace(".", np.nan), errors="coerce")
    data = data.dropna(subset=["series_id", "date", "observation_date", "value"])
    data = data[data["observation_date"] <= data["date"]]
    if data.empty:
        return pd.DataFrame()
    data = data.sort_values(["series_id", "date", "observation_date"])
    data = data.groupby(["series_id", "date"], as_index=False).tail(1)
    data["source"] = "alfred"
    return data[["series_id", "date", "value", "source", "observation_date"]]


def build_macro_shocks(root: Path, manifest_path: Path) -> int:
    frames: list[pd.DataFrame] = []
    alfred_series: set[str] = set()
    alfred_path = root / "data" / "macro" / "alfred_observations.parquet"
    if alfred_path.exists():
        alfred = pd.read_parquet(alfred_path)
        realtime = _latest_alfred_realtime_values(alfred)
        if not realtime.empty:
            alfred_series = set(realtime["series_id"].astype(str).unique())
            frames.append(realtime)
    for path, source in [
        (root / "data" / "macro" / "fred_observations.parquet", "fred"),
        (root / "data" / "macro" / "bls_observations.parquet", "bls"),
        (root / "data" / "macro" / "bea_nipa_gdp.parquet", "bea"),
        (root / "data" / "macro" / "eia_observations.parquet", "eia"),
    ]:
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        if frame.empty or not {"series_id", "value"}.issubset(frame.columns):
            continue
        date_col = "date" if "date" in frame.columns else "observation_date"
        if date_col not in frame.columns:
            continue
        frame = frame[["series_id", date_col, "value"]].copy()
        frame = frame.rename(columns={date_col: "date"})
        frame["source"] = source
        if source == "fred" and alfred_series:
            frame = frame[~frame["series_id"].astype(str).isin(alfred_series)]
            if frame.empty:
                continue
        frames.append(frame)
    if not frames:
        data = pd.DataFrame()
    else:
        data = pd.concat(frames, ignore_index=True)
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data["value"] = pd.to_numeric(data["value"].replace(".", np.nan), errors="coerce")
        data = data.dropna(subset=["series_id", "date", "value"]).sort_values(["series_id", "date"])
        data["change"] = data.groupby("series_id")["value"].diff()
        data["pct_change"] = data.groupby("series_id")["value"].pct_change()
        rolling = data.groupby("series_id")["change"].transform(lambda x: x.rolling(36, min_periods=12).std())
        data["shock_z36"] = data["change"] / rolling
    out_path = root / "data" / "macro" / "macro_shocks.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out_path, index=False)
    write_manifest(manifest_path, "success", rows=int(len(data)), output=str(out_path))
    return int(len(data))
