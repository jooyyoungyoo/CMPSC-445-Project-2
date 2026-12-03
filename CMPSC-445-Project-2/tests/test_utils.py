"""Tests for the shared helpers. Run: pytest"""
import pandas as pd

from src.utils import is_county_fips, normalize_fips, pivot_long_to_wide, to_snake_case


def test_normalize_fips_pads_and_cleans():
    raw = pd.Series([1001, "1001", "01001", 42101.0, None])
    result = normalize_fips(raw).tolist()
    assert result[:4] == ["01001", "01001", "01001", "42101"]
    assert pd.isna(result[4])


def test_is_county_fips_drops_nation_and_state_rows():
    fips = pd.Series(["00000", "42000", "42101"], dtype="string")
    assert is_county_fips(fips).tolist() == [False, False, True]


def test_to_snake_case():
    assert to_snake_case("Bachelor's degree or higher, 2019-23") == "bachelor_s_degree_or_higher_2019_23"
    assert to_snake_case("Median_Household_Income_2023") == "median_household_income_2023"


def test_pivot_long_to_wide_makes_one_row_per_county():
    long = pd.DataFrame({
        "FIPS Code": [1001, 1001, 1003, 1003],
        "Attribute": ["Poverty_rate", "Description", "Poverty_rate", "Description"],
        "Value": ["12.5", "Metro", "9.8", "Rural"],
    })
    wide = pivot_long_to_wide(long, fips_col="FIPS Code")
    assert list(wide.columns) == ["fips", "description", "poverty_rate"]
    assert wide["fips"].tolist() == ["01001", "01003"]
    assert wide["poverty_rate"].tolist() == [12.5, 9.8]
    assert wide["description"].tolist() == ["Metro", "Rural"]
