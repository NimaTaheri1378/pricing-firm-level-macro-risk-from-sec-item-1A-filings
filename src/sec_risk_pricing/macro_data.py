from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import load_dotenv
from .manifest import write_manifest


def _get_json(url: str, *, params: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    return response.json()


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
                params={"UserID": bea_key, "method": "GETDATASETLIST", "ResultFormat": "JSON"},
                timeout=timeout,
            )
            datasets = payload.get("BEAAPI", {}).get("Results", {}).get("Dataset", [])
            checks["bea"] = {"ok": True, "datasets": len(datasets)}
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
    frames: list[pd.DataFrame] = []
    for sid in series:
        payload = _get_json(
            "https://api.stlouisfed.org/fred/series/observations",
            params={
                "series_id": sid,
                "api_key": key,
                "file_type": "json",
                "observation_start": start,
                "observation_end": end,
            },
        )
        frame = pd.DataFrame(payload.get("observations", []))
        if not frame.empty:
            frame["series_id"] = sid
            frames.append(frame)
    data = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out_path, index=False)
    write_manifest(manifest_path, "success", rows=int(len(data)), series=series, output=str(out_path))
    return int(len(data))
