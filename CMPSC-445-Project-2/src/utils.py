"""Shared helpers used by both Person A and Person B.

These are finished and tested (tests/test_utils.py). Change them only after
telling your partner, because both pipelines depend on them.
"""
import re
from pathlib import Path

import joblib
import pandas as pd

from src import config


def read_csv_any_encoding(path: Path, **kwargs) -> pd.DataFrame:
    """Read a CSV, falling back to latin-1 if the file isn't valid UTF-8."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Missing {path}. See data/raw/README.md for where to download it "
            "and what to name it."
        )
    try:
        return pd.read_csv(path, **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", **kwargs)


def normalize_fips(series: pd.Series) -> pd.Series:
    """Return FIPS codes as 5-character strings with leading zeros.

    1001, 1001.0, "1001" and "01001" all become "01001". Missing values stay missing.
    Every table must use this before joining, or rows silently fail to match.
    """
    text = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    return text.str.zfill(5)


def find_fips_column(df: pd.DataFrame) -> str:
    """Find the FIPS column; its name differs between files ("FIPS", "FIPS Code", ...)."""
    for column in df.columns:
        if str(column).strip().lower().replace("_", " ").startswith("fips"):
            return column
    raise KeyError(f"No FIPS column found. Columns are: {list(df.columns)}")


def is_county_fips(fips: pd.Series) -> pd.Series:
    """True for county rows; False for the U.S. total ("00000") and state totals ("42000")."""
    return fips.notna() & ~fips.str.endswith("000")


def drop_excluded_states(df: pd.DataFrame, fips_col: str = "fips") -> pd.DataFrame:
    """Remove states we leave out of the project (see config.EXCLUDED_STATE_FIPS)."""
    state_part = df[fips_col].str[:2]
    return df.loc[~state_part.isin(config.EXCLUDED_STATE_FIPS)].copy()


def to_snake_case(name: str) -> str:
    """'Median_Household_Income_2023' -> 'median_household_income_2023'."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(name)).strip("_").lower()


def pivot_long_to_wide(df: pd.DataFrame, fips_col: str,
                       attribute_col: str = "Attribute",
                       value_col: str = "Value") -> pd.DataFrame:
    """USDA files have one row per county per measure; return one row per county.

    The result has a "fips" column plus one snake_case column per attribute.
    Columns that are all numbers are converted to numbers.
    """
    wide = df.pivot_table(index=fips_col, columns=attribute_col,
                          values=value_col, aggfunc="first").reset_index()
    wide.columns.name = None
    wide = wide.rename(columns={fips_col: "fips"})
    wide.columns = ["fips"] + [to_snake_case(c) for c in wide.columns[1:]]
    for column in wide.columns[1:]:
        converted = pd.to_numeric(wide[column], errors="coerce")
        if converted.notna().sum() == wide[column].notna().sum():
            wide[column] = converted
    wide["fips"] = normalize_fips(wide["fips"])
    return wide


def check_one_row_per_county(df: pd.DataFrame, name: str, fips_col: str = "fips") -> None:
    """Raise if any county appears more than once (a sign of a bad pivot or join)."""
    duplicates = int(df[fips_col].duplicated().sum())
    if duplicates:
        raise ValueError(f"{name}: {duplicates} duplicate FIPS codes; expected one row per county")


def save_model_bundle(model, features: list, target: str, **extra) -> Path:
    """Save the model plus the exact feature order the app must use (Person A)."""
    config.MODELS.mkdir(parents=True, exist_ok=True)
    bundle = {"model": model, "features": list(features), "target": target, **extra}
    joblib.dump(bundle, config.MODEL_PATH)
    return config.MODEL_PATH


def load_model_bundle() -> dict:
    """Load what save_model_bundle wrote (used by the app, Person B)."""
    return joblib.load(config.MODEL_PATH)
