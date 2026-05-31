from __future__ import annotations

import io
import os
import re
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .manifest import read_json, write_manifest


FRENCH_BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
FRENCH_DATASETS = {
    "ff5": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "mom": "F-F_Momentum_Factor_CSV.zip",
}


def _download_bytes(url: str, *, retries: int = 4, timeout: int = 45) -> bytes:
    last_status: int | None = None
    for attempt in range(retries + 1):
        response = requests.get(url, timeout=timeout)
        last_status = response.status_code
        if response.ok:
            return response.content
        if response.status_code not in {429, 500, 502, 503, 504} or attempt == retries:
            break
        time.sleep(min(30.0, 2.0 * (attempt + 1)))
    raise RuntimeError(f"HTTP {last_status} from {url}")


def _normalise_factor_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_").lower()
    return {"mkt_rf": "mkt_rf", "mom": "mom", "umd": "mom", "rf": "rf"}.get(cleaned, cleaned)


def _parse_french_zip(content: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            raise RuntimeError("French zip archive did not contain a CSV file")
        raw = archive.read(csv_names[0])
    text = raw.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()

    header_idx: int | None = None
    for idx, line in enumerate(lines):
        fields = [field.strip().lower() for field in line.split(",")]
        if len(fields) > 1 and (fields[0] in {"", "date"} or "mkt-rf" in fields or "mom" in fields):
            if any(field in {"mkt-rf", "rf", "mom"} for field in fields[1:]):
                header_idx = idx
                break
    if header_idx is None:
        raise RuntimeError("Could not locate French factor header row")

    data_lines = [lines[header_idx]]
    for line in lines[header_idx + 1 :]:
        first = line.split(",", 1)[0].strip()
        if not re.fullmatch(r"\d{6}", first):
            break
        data_lines.append(line)
    frame = pd.read_csv(io.StringIO("\n".join(data_lines)))
    first_col = frame.columns[0]
    frame = frame.rename(columns={first_col: "yyyymm"})
    frame = frame[frame["yyyymm"].astype(str).str.fullmatch(r"\d{6}", na=False)].copy()
    frame["date"] = pd.to_datetime(frame["yyyymm"].astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
    rename = {col: _normalise_factor_name(str(col)) for col in frame.columns if col not in {"yyyymm", "date"}}
    frame = frame.rename(columns=rename)
    factor_cols = [col for col in frame.columns if col not in {"yyyymm", "date"}]
    for col in factor_cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce") / 100.0
    return frame[["date", *factor_cols]].dropna(subset=["date"]).sort_values("date")


def fetch_french_factors(start: str, end: str, out_path: Path, manifest_path: Path) -> int:
    expected_urls = {
        key: f"{FRENCH_BASE_URL}/{filename}" for key, filename in FRENCH_DATASETS.items()
    }
    existing = read_json(manifest_path)
    if (
        existing.get("status") == "success"
        and existing.get("source_urls") == expected_urls
        and out_path.exists()
    ):
        return int(existing.get("rows", 0))

    frames: list[pd.DataFrame] = []
    for key, url in expected_urls.items():
        content = _download_bytes(url)
        frame = _parse_french_zip(content)
        duplicate_cols = [col for col in frame.columns if col != "date" and any(col in f.columns for f in frames)]
        if duplicate_cols:
            frame = frame.drop(columns=duplicate_cols)
        frames.append(frame)
        time.sleep(0.5)
    data = frames[0]
    for frame in frames[1:]:
        data = data.merge(frame, on="date", how="outer")
    data = data.sort_values("date")
    data = data[
        (data["date"] >= pd.to_datetime(start, errors="coerce"))
        & (data["date"] <= pd.to_datetime(end, errors="coerce") + pd.offsets.MonthEnd(0))
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    data.to_parquet(tmp, index=False)
    os.replace(tmp, out_path)
    write_manifest(
        manifest_path,
        "success",
        rows=int(len(data)),
        columns=[col for col in data.columns if col != "date"],
        source_urls=expected_urls,
        output=str(out_path),
    )
    return int(len(data))
