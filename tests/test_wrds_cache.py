import pandas as pd

from sec_risk_pricing.manifest import write_manifest
from sec_risk_pricing.pipeline import _comp_company_universe


def test_comp_company_universe_uses_cached_extract(tmp_path):
    out = tmp_path / "data" / "wrds" / "comp_company_cik.parquet"
    manifest = tmp_path / "manifests" / "wrds" / "comp_company_cik.json"
    out.parent.mkdir(parents=True)
    expected = pd.DataFrame({"gvkey": ["001004"], "cik": ["0000001750"]})
    expected.to_parquet(out, index=False)
    write_manifest(manifest, "success", rows=1, output=str(out), source="test")

    result = _comp_company_universe(tmp_path, {"selected": {}})

    pd.testing.assert_frame_equal(result, expected)
