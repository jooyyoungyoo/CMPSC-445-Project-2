"""Tests for src/features.py on small files shaped exactly like the USDA downloads.

Run: pytest
"""
import math

import pandas as pd
import pytest

from src import config
from src import features as feat

# Three Pennsylvania counties, plus rows the pipeline must drop:
# the U.S. total (0), the Pennsylvania total (42000) and an Alaska county (2013).
COUNTIES = {"42001": 100_000, "42003": 1_200_000, "42005": 60_000}
DROPPED = ["0", "42000", "2013"]


def write_long(path, fips_col, attrs, encoding="utf-8", name_col="Area_Name", state_col="State"):
    rows = []
    for fips in DROPPED + list(COUNTIES):
        for attribute, value in attrs(fips).items():
            rows.append({fips_col: int(fips) if fips_col != "FIPS" else fips.zfill(5),
                         state_col: "PA", name_col: "Doña Test", "Attribute": attribute, "Value": value})
    pd.DataFrame(rows).to_csv(path, index=False, encoding=encoding)


@pytest.fixture
def usda_files(tmp_path, monkeypatch):
    raw = {
        "education": tmp_path / "education.csv",
        "unemployment_income": tmp_path / "unemployment_income.csv",
        "poverty": tmp_path / "poverty.csv",
        "population": tmp_path / "population.csv",
        "rucc": tmp_path / "rucc_2023.csv",
    }
    # Education is latin-1 encoded in the real download; test the fallback.
    write_long(raw["education"], "FIPS Code", lambda f: {
        "Percent of adults with a bachelor's degree or higher, 2019-23": 30.0,
        "Percent of adults who are not high school graduates, 2019-23": 8.0,
        "Bachelor's degree or higher, 1970": 5.0,
    }, encoding="latin-1", name_col="Area name")
    write_long(raw["unemployment_income"], "FIPS_Code", lambda f: {
        "Unemployment_rate_2023": 4.0, "Median_Household_Income_2022": 1.0})
    # One county has a missing poverty rate, to test the state-median fill.
    write_long(raw["poverty"], "FIPS_Code", lambda f: {
        "MEDHHINC_2023": 65_000, "PCTPOVALL_2023": "" if f == "42005" else 11.0}, state_col="Stabr")
    write_long(raw["population"], "FIPStxt", lambda f: {
        "CENSUS_2020_POP": COUNTIES.get(f, 1000),
        "POP_ESTIMATE_2023": COUNTIES.get(f, 1000) * 1.02,
        "R_NET_MIG_2023": 3.5})
    write_long(raw["rucc"], "FIPS", lambda f: {"RUCC_2023": 2, "Description": "Metro"},
               name_col="County_Name")

    monkeypatch.setattr(config, "RAW_FILES", {**config.RAW_FILES, **raw})
    monkeypatch.setattr(config, "DATA_PROCESSED", tmp_path / "processed")
    monkeypatch.setattr(config, "FEATURES_CSV", tmp_path / "processed" / "features.csv")
    monkeypatch.setattr(feat, "FEATURE_TABLE_MD", tmp_path / "feature_table.md")
    return tmp_path


def test_main_builds_one_row_per_county(usda_files):
    feat.main()
    out = pd.read_csv(config.FEATURES_CSV, dtype={"fips": "string"})

    assert out["fips"].tolist() == ["42001", "42003", "42005"]  # totals and Alaska dropped
    assert list(out.columns) == ["fips"] + feat.MODEL_FEATURES
    assert not out[feat.MODEL_FEATURES].isna().any().any()

    philly_area = out.set_index("fips").loc["42003"]
    assert philly_area["income_thousands"] == pytest.approx(65.0)
    assert philly_area["log_population"] == pytest.approx(math.log10(1_224_000))
    assert philly_area["pop_change_pct"] == pytest.approx(2.0)
    assert philly_area["rucc_2023"] == 2


def test_missing_value_filled_with_state_median(usda_files):
    feat.main()
    out = pd.read_csv(config.FEATURES_CSV, dtype={"fips": "string"}).set_index("fips")
    assert out.at["42005", "poverty_rate"] == pytest.approx(11.0)


def test_feature_table_written(usda_files):
    feat.main()
    table = feat.FEATURE_TABLE_MD.read_text(encoding="utf-8")
    for column in feat.MODEL_FEATURES:
        assert f"`{column}`" in table


def test_every_model_feature_is_documented():
    assert set(feat.MODEL_FEATURES) == set(feat.FEATURE_INFO)
