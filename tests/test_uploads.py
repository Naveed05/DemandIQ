from io import BytesIO

import pandas as pd
import pytest

from demandiq.data import validate_sales_frame
from demandiq.uploads import map_columns, read_upload


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
def test_upload_mapping_preserves_text_identifiers(suffix):
    source = pd.DataFrame({
        "Day": ["2026-01-01"], "Shop": ["001"], "SKU": ["NA"], "Units": [4]
    })
    buffer = BytesIO()
    if suffix == "csv":
        buffer.write(source.to_csv(index=False).encode())
    else:
        source.to_excel(buffer, index=False, engine="openpyxl")
    frame = read_upload(buffer, f"sales.{suffix}")
    mapped = map_columns(frame, {
        "date": "Day", "store_id": "Shop", "product_id": "SKU", "sales": "Units"
    })
    result = validate_sales_frame(mapped)
    assert result.loc[0, "store_id"] == "001"
    assert result.loc[0, "product_id"] == "NA"
    assert result.loc[0, "sales"] == 4


def test_mapping_rejects_reused_or_missing_columns():
    frame = pd.DataFrame({"A": [1]})
    with pytest.raises(ValueError, match="different"):
        map_columns(frame, {"sales": "A", "date": "A"})
    with pytest.raises(ValueError, match="missing"):
        map_columns(frame, {"sales": "B"})


@pytest.mark.parametrize("filename", ["bad.xlsx", "bad.pdf", "bad.csv"])
def test_invalid_upload(filename):
    with pytest.raises(ValueError):
        read_upload(BytesIO(b""), filename)
