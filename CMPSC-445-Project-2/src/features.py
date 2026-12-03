"""Person B: build one row of features per county from the USDA files.

Inputs: data/raw/education.csv, unemployment_income.csv, poverty.csv,
        population.csv, rucc_2023.csv
Output: data/processed/features.csv  (one row per county: fips + feature columns)

Run   : python -m src.features

Workflow:
  1. Run once as-is. It pivots every file to one row per county and prints the
     available column names.
  2. Fill in FEATURE_COLUMNS below with the columns you want.
  3. Fill in engineer_features(), then run again.
"""
import pandas as pd

from src import config
from src.utils import (check_one_row_per_county, drop_excluded_states, find_fips_column,
                       is_county_fips, pivot_long_to_wide, read_csv_any_encoding)

SOURCES = ["education", "unemployment_income", "poverty", "population", "rucc"]

# TODO (Person B): map the name we use -> the column printed by step 1.
# Use 2023 values (or the 2019-23 ACS period) to match the 2024 election.
# Example: "pct_bachelors": "bachelor_s_degree_or_higher_2019_23",
FEATURE_COLUMNS = {
    # "pct_bachelors": "...",
    # "pct_no_hs_diploma": "...",
    # "median_household_income": "...",
    # "unemployment_rate": "...",
    # "poverty_rate": "...",
    # "population": "...",
    # "population_change": "...",
    # "rucc_2023": "...",
}

def load_source(name: str) -> pd.DataFrame:
    """Load one USDA file and return one row per county: fips + one column per measure.

    County and state names come from targets.csv (Person A), so they're not kept here.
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
    """Keep fips + the chosen feature columns, renamed to our names."""
    if not FEATURE_COLUMNS:
        print("\nFEATURE_COLUMNS is empty. Pick from these columns, then run again:\n")
        for column in combined.columns:
            print("  ", column)
        raise SystemExit(1)
    missing = [src for src in FEATURE_COLUMNS.values() if src not in combined.columns]
    if missing:
        raise KeyError(f"These FEATURE_COLUMNS sources don't exist: {missing}")
    keep = {"fips": "fips", **{v: k for k, v in FEATURE_COLUMNS.items()}}
    return combined[list(keep)].rename(columns=keep)


def engineer_features(features: pd.DataFrame) -> pd.DataFrame:
    """Create model-ready features.

    TODO (Person B), for example:
      - log_population = np.log10(population)
      - income_thousands = median_household_income / 1000
      - decide how to handle missing values (fill with the state median, or drop)
      - write down why each feature is included, for report section 4
    """
    return features


def main() -> None:
    tables = {name: load_source(name) for name in SOURCES}
    for name, table in tables.items():
        print(f"{name:<20} {len(table):>5,} counties, {table.shape[1] - 1:>3} columns")

    combined = combine_sources(tables)
    print(f"Counties in every file: {len(combined):,}")

    features = engineer_features(select_features(combined))
    check_one_row_per_county(features, "features")

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    features.to_csv(config.FEATURES_CSV, index=False)
    print(f"Saved {config.FEATURES_CSV} ({len(features):,} rows, "
          f"{features.shape[1] - 1} features)")


if __name__ == "__main__":
    main()
