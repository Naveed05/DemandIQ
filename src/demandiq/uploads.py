"""Read uploaded tables without silently converting text SKU identifiers."""

from pathlib import Path
from typing import BinaryIO
from zipfile import BadZipFile

import pandas as pd
from openpyxl.utils.exceptions import InvalidFileException


def read_upload(source: BinaryIO, filename: str) -> pd.DataFrame:
    """Read CSV or the first worksheet of an XLSX file as text."""
    source.seek(0)
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".csv":
            return pd.read_csv(source, dtype=str, keep_default_na=False)
        if suffix == ".xlsx":
            return pd.read_excel(
                source, engine="openpyxl", dtype=str, keep_default_na=False
            )
    except (ValueError, OSError, BadZipFile, InvalidFileException, KeyError) as exc:
        raise ValueError("Could not read the uploaded table. Check its format.") from exc
    raise ValueError("Upload a CSV or XLSX file.")


def map_columns(frame: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Select source columns by canonical target name; reject ambiguous mappings."""
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Choose a different source column for each required field.")
    if not set(mapping.values()).issubset(frame.columns):
        raise ValueError("A selected source column is missing.")
    return frame.loc[:, list(mapping.values())].rename(
        columns={source: target for target, source in mapping.items()}
    )
