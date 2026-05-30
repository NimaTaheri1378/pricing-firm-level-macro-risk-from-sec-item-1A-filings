from pathlib import Path

from sec_risk_pricing.audit import scan_tracked_files


def test_audit_scans_without_git(tmp_path: Path):
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    assert scan_tracked_files(tmp_path) == []
