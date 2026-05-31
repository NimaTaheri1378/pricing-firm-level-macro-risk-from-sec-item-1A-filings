from __future__ import annotations

import re
import time
from functools import lru_cache
from html import unescape
from pathlib import Path
from typing import Any

import requests

from .config import require_secret
from .manifest import write_manifest


SEC_BASE = "https://data.sec.gov"
SEC_ARCHIVE_BASE = "https://www.sec.gov/Archives/edgar/data"


@lru_cache(maxsize=1)
def _sec_user_agent() -> str:
    return require_secret("SEC_USER_AGENT")


def headers() -> dict[str, str]:
    return {
        "User-Agent": _sec_user_agent(),
        "Accept-Encoding": "gzip, deflate",
        "Host": "data.sec.gov",
    }


def fetch_submissions(cik: str, timeout: int = 30) -> dict[str, Any]:
    cik10 = str(cik).zfill(10)
    response = requests.get(f"{SEC_BASE}/submissions/CIK{cik10}.json", headers=headers(), timeout=timeout)
    response.raise_for_status()
    return response.json()


def fetch_submission_file(name: str, timeout: int = 30) -> dict[str, Any]:
    response = requests.get(f"{SEC_BASE}/submissions/{name}", headers=headers(), timeout=timeout)
    response.raise_for_status()
    return response.json()


def fetch_archive_document(
    cik: str,
    accession: str,
    primary_doc: str,
    timeout: int = 45,
    session: requests.Session | None = None,
) -> str:
    cik_int = str(int(str(cik)))
    accession_clean = accession.replace("-", "")
    url = f"{SEC_ARCHIVE_BASE}/{cik_int}/{accession_clean}/{primary_doc}"
    req_headers = headers().copy()
    req_headers["Host"] = "www.sec.gov"
    client = session or requests
    response = client.get(url, headers=req_headers, timeout=timeout)
    response.raise_for_status()
    return response.text


def recent_filings_table(submissions: dict[str, Any]) -> list[dict[str, Any]]:
    recent = submissions.get("filings", {}).get("recent", {})
    accessions = recent.get("accessionNumber", [])
    rows = []
    for idx, accession in enumerate(accessions):
        rows.append(
            {
                "accession": accession,
                "form": recent.get("form", [None] * len(accessions))[idx],
                "filing_date": recent.get("filingDate", [None] * len(accessions))[idx],
                "acceptance_datetime": recent.get("acceptanceDateTime", [None] * len(accessions))[idx],
                "primary_document": recent.get("primaryDocument", [None] * len(accessions))[idx],
            }
        )
    return rows


def _filings_block_to_rows(block: dict[str, Any]) -> list[dict[str, Any]]:
    accessions = block.get("accessionNumber", [])
    rows = []
    for idx, accession in enumerate(accessions):
        rows.append(
            {
                "accession": accession,
                "form": block.get("form", [None] * len(accessions))[idx],
                "filing_date": block.get("filingDate", [None] * len(accessions))[idx],
                "acceptance_datetime": block.get("acceptanceDateTime", [None] * len(accessions))[idx],
                "primary_document": block.get("primaryDocument", [None] * len(accessions))[idx],
            }
        )
    return rows


def all_submission_rows(cik: str, delay_seconds: float = 0.2) -> list[dict[str, Any]]:
    submissions = fetch_submissions(cik)
    rows = recent_filings_table(submissions)
    for file_info in submissions.get("filings", {}).get("files", []):
        name = file_info.get("name")
        if not name:
            continue
        time.sleep(delay_seconds)
        try:
            rows.extend(_filings_block_to_rows(fetch_submission_file(name)))
        except requests.HTTPError:
            continue
    for row in rows:
        row["cik"] = str(cik).zfill(10)
    return rows


def html_to_text(html: str) -> str:
    text = re.sub(r"(?is)<!--.*?-->", " ", html)
    text = re.sub(r"(?is)<(script|style|ix:header|table)\b.*?</\1>", " ", text)
    text = re.sub(r"(?is)<br\s*/?>", "\n", text)
    text = re.sub(r"(?is)</(p|div|tr|li|h[1-6])\s*>", "\n", text)
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    text = unescape(text)
    text = re.sub(r"\xa0", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_item_1a(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text)
    lower = normalized.lower()
    starts = [
        m.start()
        for m in re.finditer(r"item\s+1a[\.\:\-]?\s+risk\s+factors", lower, flags=re.IGNORECASE)
    ]
    if not starts:
        return ""
    start = starts[0]
    end_candidates = []
    for pattern in [
        r"item\s+1b[\.\:\-]?\s+unresolved",
        r"item\s+2[\.\:\-]?\s+properties",
        r"item\s+7[\.\:\-]?\s+management",
    ]:
        match = re.search(pattern, lower[start + 20 :], flags=re.IGNORECASE)
        if match:
            end_candidates.append(start + 20 + match.start())
    end = min(end_candidates) if end_candidates else min(len(normalized), start + 200_000)
    return normalized[start:end].strip()


def sec_smoke(manifest_path: Path, cik: str = "320193", delay_seconds: float = 0.2) -> dict[str, Any]:
    payload = fetch_submissions(cik)
    rows = recent_filings_table(payload)
    target = next((row for row in rows if row["form"] in {"10-K", "10-K/A"}), None)
    status: dict[str, Any] = {
        "cik": str(cik).zfill(10),
        "recent_rows": len(rows),
        "found_10k": bool(target),
    }
    if target:
        time.sleep(delay_seconds)
        html = fetch_archive_document(cik, target["accession"], target["primary_document"])
        section = extract_item_1a(html_to_text(html))
        status.update(
            {
                "form": target["form"],
                "filing_date": target["filing_date"],
                "item_1a_chars": len(section),
            }
        )
    write_manifest(manifest_path, "success" if status.get("found_10k") else "partial", **status)
    return status


def latest_item_1a(cik: str = "320193", delay_seconds: float = 0.2) -> str:
    payload = fetch_submissions(cik)
    target = next(
        (row for row in recent_filings_table(payload) if row["form"] in {"10-K", "10-K/A"}),
        None,
    )
    if not target:
        return ""
    time.sleep(delay_seconds)
    html = fetch_archive_document(cik, target["accession"], target["primary_document"])
    return extract_item_1a(html_to_text(html))
