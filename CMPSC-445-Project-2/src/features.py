"""Build one row of features per county from the USDA files.

Inputs: data/raw/education.csv, unemployment_income.csv, poverty.csv,
        population.csv, rucc_2023.csv
Output: data/processed/features.csv  (one row per county: fips + model features)
        report/feature_table.md      (feature table for report section 4)

Run   : python -m src.features

Steps:
  1. Load each USDA file and pivot it from "one row per county per measure"
     to "one row per county".
  2. Join the five files on fips and keep the source columns in SOURCE_COLUMNS.
  3. Engineer the model features (log population, % change, income in $1,000s).
  4. Fill the few missing values with the state median.
  5. Save features.csv and the feature table.
"""
import numpy as np
import pandas as pd

from src import config
from src.utils import (check_one_row_per_county, drop_excluded_states, find_fips_column,
                       is_county_fips, pivot_long_to_wide, read_csv_any_encoding)

SOURCES = ["education", "unemployment_income", "poverty", "population", "rucc"]

# Our name -> column in the pivoted USDA tables (snake_case of the file's "Attribute").
# 2023 values (2019-23 for the ACS education estimates) line up with the 2024 election.
SOURCE_COLUMNS = {
    "pct_bachelors": "percent_of_adults_with_a_bachelor_s_degree_or_higher_2019_23",  # education
    "pct_no_hs_diploma": "percent_of_adults_who_are_not_high_school_graduates_2019_23",  # education
    "median_household_income": "medhhinc_2023",   # poverty file (SAIPE, 2023)
    "poverty_rate": "pctpovall_2023",             # poverty
    "unemployment_rate": "unemployment_rate_2023",  # unemployment_income
    "population": "pop_estimate_2023",            # population
    "census_2020_pop": "census_2020_pop",         # population (for % change)
    "net_migration_rate": "r_net_mig_2023",       # population
    "rucc_2023": "rucc_2023",                     # rucc
}

# The columns the model uses, in order. Each one is explained in FEATURE_INFO.
MODEL_FEATURES = [
    "pct_bachelors",
    "pct_no_hs_diploma",
    "income_thousands",
    "poverty_rate",
    "unemployment_rate",
    "log_population",
    "pop_change_pct",
    "net_migration_rate",
    "rucc_2023",
]

# Label, unit, source and the reason each feature is in the model.
# Used by the app (labels) and by report/feature_table.md (report section 4).
FEATURE_INFO = {
    "pct_bachelors": {
        "label": "Adults with a bachelor's degree", "unit": "%",
        "source": "USDA education file (ACS 2019-23)",
        "why": "Education is one of the strongest dividing lines in recent U.S. elections.",
    },
    "pct_no_hs_diploma": {
        "label": "Adults without a high school diploma", "unit": "%",
        "source": "USDA education file (ACS 2019-23)",
        "why": "Captures the low end of the education gap, separately from college degrees.",
    },
    "income_thousands": {
        "label": "Median household income", "unit": "$1,000s",
        "source": "USDA poverty file (SAIPE 2023)",
        "why": "Tests whether economic well-being lines up with lopsided voting.",
    },
    "poverty_rate": {
        "label": "Poverty rate", "unit": "%",
        "source": "USDA poverty file (SAIPE 2023)",
        "why": "Economic hardship, which income alone can hide in unequal counties.",
    },
    "unemployment_rate": {
        "label": "Unemployment rate", "unit": "%",
        "source": "USDA unemployment file (BLS LAUS 2023)",
        "why": "Short-term economic stress in the year before the election.",
    },
    "log_population": {
        "label": "Population (log10)", "unit": "log10 people",
        "source": "USDA population file (Census estimates 2023)",
        "why": "County size; the log keeps a few huge counties from dominating.",
    },
    "pop_change_pct": {
        "label": "Population change since 2020", "unit": "%",
        "source": "USDA population file (Census 2020 and 2023 estimate)",
        "why": "Growing and shrinking places may vote differently.",
    },
    "net_migration_rate": {
        "label": "Net migration rate", "unit": "per 1,000 people",
        "source": "USDA population file (Census estimates 2023)",
        "why": "People moving in or out can reshape a county's politics.",
    },
    "rucc_2023": {
        "label": "Rural-urban code", "unit": "1 = big metro, 9 = most rural",
        "source": "USDA Rural-Urban Continuum Codes 2023",
        "why": "The urban-rural divide is a central pattern in county voting.",
    },
}

FEATURE_TABLE_MD = config.ROOT / "report" / "feature_table.md"


def load_source(name: str) -> pd.DataFrame:
    """Load one USDA file and return one row per county: fips + one column per measure.

    County and state names come from targets.csv, so they're not kept here.
    """
    raw = read_csv_any_encoding(config.RAW_FILES[name])
    if not {"Attribute", "Value"}.issubset(raw.columns):
        raise KeyError(f"{name}: expected 'Attribute' and 'Value' columns, got {list(raw.columns)}")
    wide = pivot_long_to_wide(raw, fips_col=find_fips_column(raw))
    wide = wide[is_county_fips(wide["fips"])]
    wide = drop_excluded_states(wide)
    check_one_row_per_county(wide, name)
    return wide


def combine_sources(tables: dict) -> pd.DataFrame:
    """Join every source on fips (keeps counties that appear in all files)."""
    combined = None
    for name, table in tables.items():
        if combined is None:
            combined = table
            continue
        new_cols = ["fips"] + [c for c in table.columns if c not in combined.columns]
        combined = combined.merge(table[new_cols], on="fips", how="inner")
    return combined


def select_features(combined: pd.DataFrame) -> pd.DataFrame:
    """Keep fips + the source columns, renamed to our names."""
    missing = [src for src in SOURCE_COLUMNS.values() if src not in combined.columns]
    if missing:
        raise KeyError(f"These SOURCE_COLUMNS don't exist in the USDA files: {missing}")
    keep = {"fips": "fips", **{v: k for k, v in SOURCE_COLUMNS.items()}}
    selected = combined[list(keep)].rename(columns=keep)
    for column in selected.columns[1:]:
        selected[column] = pd.to_numeric(selected[column], errors="coerce")
    return selected


def engineer_features(selected: pd.DataFrame) -> pd.DataFrame:
    """Turn the source columns into the model features in MODEL_FEATURES."""
    features = selected[["fips"]].copy()
    features["pct_bachelors"] = selected["pct_bachelors"]
    features["pct_no_hs_diploma"] = selected["pct_no_hs_diploma"]
    features["income_thousands"] = selected["median_household_income"] / 1000
    features["poverty_rate"] = selected["poverty_rate"]
    features["unemployment_rate"] = selected["unemployment_rate"]
    # Population spans ~100 to ~10 million people; log10 puts it on a 2-7 scale.
    features["log_population"] = np.log10(selected["population"].where(selected["population"] > 0))
    features["pop_change_pct"] = (
        (selected["population"] - selected["census_2020_pop"]) / selected["census_2020_pop"] * 100
    )
    features["net_migration_rate"] = selected["net_migration_rate"]
    features["rucc_2023"] = selected["rucc_2023"]
    return features[["fips"] + MODEL_FEATURES]


def fill_missing(features: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values with the state's median, then the national median.

    Only a handful of small counties have gaps (e.g. suppressed estimates), so
    filling keeps them in the model instead of dropping whole counties.
    """
    features = features.copy()
    state = features["fips"].str[:2]
    gaps = features[MODEL_FEATURES].isna().sum()
    for column in MODEL_FEATURES:
        features[column] = features[column].fillna(features.groupby(state)[column].transform("median"))
        features[column] = features[column].fillna(features[column].median())
    if gaps.sum():
        print("Filled missing values:", {c: int(n) for c, n in gaps.items() if n})
    return features


def write_feature_table(features: pd.DataFrame) -> None:
    """Write the feature table for report section 4 (name, source, why, range)."""
    lines = [
        "# Feature table",
        "",
        f"Generated by `python -m src.features` from {len(features):,} counties.",
        "",
        "| Feature | Meaning (unit) | Source | Median | Min | Max | Why it's included |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for column in MODEL_FEATURES:
        info = FEATURE_INFO[column]
        values = features[column]
        lines.append(
            f"| `{column}` | {info['label']} ({info['unit']}) | {info['source']} | "
            f"{values.median():,.1f} | {values.min():,.1f} | {values.max():,.1f} | {info['why']} |"
        )
    FEATURE_TABLE_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    tables = {name: load_source(name) for name in SOURCES}
    for name, table in tables.items():
        print(f"{name:<20} {len(table):>5,} counties, {table.shape[1] - 1:>3} columns")

    combined = combine_sources(tables)
    print(f"Counties in every file: {len(combined):,}")

    features = fill_missing(engineer_features(select_features(combined)))
    check_one_row_per_county(features, "features")

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    features.to_csv(config.FEATURES_CSV, index=False)
    write_feature_table(features)
    print(f"Saved {config.FEATURES_CSV} ({len(features):,} rows, {len(MODEL_FEATURES)} features)")
    print(f"Saved {FEATURE_TABLE_MD}")
    print(features[MODEL_FEATURES].describe().round(2).T[["mean", "min", "50%", "max"]])


if __name__ == "__main__":
    main()
