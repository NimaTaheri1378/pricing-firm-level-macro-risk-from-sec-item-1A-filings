import io
import zipfile

from sec_risk_pricing.factor_data import _parse_french_zip


def _zip_text(name: str, text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, text)
    return buffer.getvalue()


def test_parse_french_zip_extracts_monthly_percent_factors():
    content = _zip_text(
        "ff.csv",
        "Header line\n,Mkt-RF,SMB,HML,RMW,CMA,RF\n202001,1.50,0.20,-0.10,0.30,0.40,0.01\nAnnual Factors\n",
    )

    frame = _parse_french_zip(content)

    assert list(frame.columns) == ["date", "mkt_rf", "smb", "hml", "rmw", "cma", "rf"]
    assert str(frame.loc[0, "date"].date()) == "2020-01-31"
    assert round(frame.loc[0, "mkt_rf"], 6) == 0.015
    assert round(frame.loc[0, "rf"], 6) == 0.0001


def test_parse_french_zip_handles_momentum_file():
    content = _zip_text(
        "mom.csv",
        "Header line\n,Mom\n202001,2.25\nCopyright\n",
    )

    frame = _parse_french_zip(content)

    assert list(frame.columns) == ["date", "mom"]
    assert round(frame.loc[0, "mom"], 6) == 0.0225
