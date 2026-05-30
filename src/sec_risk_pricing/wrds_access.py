from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .manifest import write_manifest


WRDS_FAMILIES = {
    "crsp": ("crsp", "stock"),
    "compustat": ("comp", "compustat", "fund"),
    "ccm": ("ccm", "link"),
    "sec": ("sec", "filing", "edgar", "wrdssec"),
    "ibes": ("ibes", "i/b/e/s"),
}


def pgpass_status() -> dict[str, Any]:
    path = Path.home() / ".pgpass"
    return {
        "exists": path.exists(),
        "permissions": oct(path.stat().st_mode)[-3:] if path.exists() else None,
    }


def connect_wrds():
    import wrds

    return wrds.Connection()


def smoke_wrds(manifest_path: Path) -> dict[str, Any]:
    status = {"pgpass": pgpass_status()}
    try:
        db = connect_wrds()
        try:
            test = db.raw_sql("select 1 as ok")
            libraries = db.list_libraries()
            status.update(
                {
                    "connection": "ok",
                    "sql_smoke_rows": int(len(test)),
                    "libraries_visible": int(len(libraries)),
                }
            )
        finally:
            db.close()
        write_manifest(manifest_path, "success", **status)
        return status
    except Exception as exc:
        status.update({"connection": "failed", "error_type": type(exc).__name__, "error": str(exc)})
        write_manifest(manifest_path, "failed", **status)
        raise


def _family_score(name: str, tokens: tuple[str, ...]) -> bool:
    low = name.lower()
    return any(token in low for token in tokens)


def _tables_for(db, library: str) -> list[str]:
    try:
        return list(db.list_tables(library=library))
    except TypeError:
        return list(db.list_tables(library))
    except Exception:
        return []


def _describe_columns(db, library: str, table: str) -> list[str]:
    try:
        desc = db.describe_table(library=library, table=table)
    except TypeError:
        desc = db.describe_table(library, table)
    except Exception:
        return []
    if isinstance(desc, pd.DataFrame):
        if "name" in desc.columns:
            return [str(x).lower() for x in desc["name"].dropna().tolist()]
        if "column_name" in desc.columns:
            return [str(x).lower() for x in desc["column_name"].dropna().tolist()]
    return []


def discover_schema(output_path: Path, manifest_path: Path) -> dict[str, Any]:
    db = connect_wrds()
    try:
        libraries = list(db.list_libraries())
        family_libs: dict[str, list[str]] = {}
        for family, tokens in WRDS_FAMILIES.items():
            family_libs[family] = sorted(
                lib for lib in libraries if _family_score(str(lib), tokens)
            )[:25]

        candidates: dict[str, Any] = {"libraries_visible": len(libraries), "families": family_libs}
        tables_by_family: dict[str, dict[str, list[str]]] = {}
        selected: dict[str, str | None] = {}
        for family, libs in family_libs.items():
            tables_by_family[family] = {}
            for lib in libs[:10]:
                tables = _tables_for(db, lib)
                tables_by_family[family][lib] = tables[:200]

        def choose(family: str, table_names: list[str]) -> str | None:
            for lib, tables in tables_by_family.get(family, {}).items():
                low_map = {table.lower(): table for table in tables}
                for name in table_names:
                    if name.lower() in low_map:
                        return f"{lib}.{low_map[name.lower()]}"
            for lib, tables in tables_by_family.get(family, {}).items():
                for table in tables:
                    table_low = table.lower()
                    if any(name.lower() in table_low for name in table_names):
                        return f"{lib}.{table}"
            return None

        selected["crsp_monthly"] = choose("crsp", ["msf", "msf_v2"])
        selected["crsp_daily"] = choose("crsp", ["dsf", "dsf_v2"])
        selected["crsp_names"] = choose("crsp", ["msenames", "stocknames", "names"])
        selected["comp_funda"] = choose("compustat", ["funda", "aco_pnfnda"])
        selected["comp_fundq"] = choose("compustat", ["fundq"])
        selected["comp_company"] = choose("compustat", ["company", "security"])
        selected["ccm_link"] = choose("ccm", ["ccmxpf_linktable", "ccmxpf_lnkhist", "linktable"])

        sec_tables: list[str] = []
        for lib, tables in tables_by_family.get("sec", {}).items():
            for table in tables:
                sec_tables.append(f"{lib}.{table}")
        selected["sec_candidate_tables"] = sec_tables[:50]

        column_samples = {}
        for label, value in selected.items():
            if isinstance(value, str) and "." in value:
                lib, table = value.split(".", 1)
                column_samples[label] = _describe_columns(db, lib, table)

        schema = {
            "selected": selected,
            "column_samples": column_samples,
            "candidates": candidates,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(yaml.safe_dump(schema, sort_keys=False), encoding="utf-8")
        write_manifest(manifest_path, "success", selected=selected, output=str(output_path))
        return schema
    except Exception as exc:
        write_manifest(
            manifest_path,
            "failed",
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise
    finally:
        db.close()


def raw_sql_to_parquet(db, query: str, out_path: Path, manifest_path: Path) -> int:
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    frame = db.raw_sql(query)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, out_path)
    write_manifest(
        manifest_path,
        "success",
        rows=int(len(frame)),
        columns=list(frame.columns),
        output=str(out_path),
        query=query,
    )
    return int(len(frame))
