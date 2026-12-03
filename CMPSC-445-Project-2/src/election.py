"""Person A: clean the MIT county presidential returns and build the target columns.

Input : data/raw/countypres_2000-2024.csv
Output: data/processed/targets.csv  (one row per county per election year)

Run   : python -m src.election

Columns targets.csv must have (Person B's app and src/merge.py rely on them):
    fips         5-character string, e.g. "42101"
    state        state name
    county_name  county name
    year         election year
    rep_pct      Republican share of all votes, 0-100
    dem_pct      Democratic share of all votes, 0-100
    margin       rep_pct - dem_pct  (positive = Republican lead)
    abs_margin   |margin|  <- main polarization measure
    landslide    1 if abs_margin > config.LANDSLIDE_THRESHOLD else 0
    shift_16_24  margin in 2024 minus margin in 2016 (filled on 2024 rows only)
"""
import pandas as pd

from src import config
from src.utils import drop_excluded_states, normalize_fips, read_csv_any_encoding


def load_returns() -> pd.DataFrame:
    """Load the raw MIT file and add a clean "fips" column."""
    df = read_csv_any_encoding(config.RAW_FILES["election"], dtype={"county_fips": "string"})
    df["fips"] = normalize_fips(df["county_fips"])
    df = df.dropna(subset=["fips"])
    return drop_excluded_states(df)


def county_party_votes(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per fips + year + party with that party's total votes,
    plus the county's total votes.

    TODO (Person A):
      - In 2020 and later some counties report votes split by method in the
        "mode" column (e.g. ABSENTEE, EARLY VOTING, ELECTION DAY) instead of
        one TOTAL row. Keeping only mode == "TOTAL" drops ~1,000 counties.
      - For each county and year: if it has a TOTAL row, use the TOTAL rows;
        otherwise add up all of its mode rows. (Adding TOTAL and mode rows
        together would double-count.)
      - Check the codebook (County Presidential Returns 2000-2024.md) for the
        exact column names: candidatevotes, totalvotes, party, mode, ...
    """
    raise NotImplementedError("Person A: write county_party_votes() in src/election.py")


def build_targets(votes: pd.DataFrame) -> pd.DataFrame:
    """Turn party votes into one row per county per year with the target columns.

    TODO (Person A):
      - rep_pct = REPUBLICAN votes / total votes * 100; same for DEMOCRAT
      - margin = rep_pct - dem_pct; abs_margin = margin.abs()
      - landslide = (abs_margin > config.LANDSLIDE_THRESHOLD).astype(int)
      - keep fips, state, county_name, year and the columns listed at the top of this file
    """
    raise NotImplementedError("Person A: write build_targets() in src/election.py")


def add_shift(targets: pd.DataFrame) -> pd.DataFrame:
    """Add shift_16_24 = margin(2024) - margin(2016) to each 2024 row.

    TODO (Person A): pivot margin by year, subtract, merge back on fips.
    Optional: only needed if you model the shift as an extension.
    """
    targets = targets.copy()
    targets["shift_16_24"] = pd.NA
    return targets


def main() -> None:
    returns = load_returns()
    print(f"Loaded {len(returns):,} raw rows for {returns['fips'].nunique():,} counties")

    votes = county_party_votes(returns)
    targets = add_shift(build_targets(votes))

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    targets.to_csv(config.TARGETS_CSV, index=False)

    latest = targets[targets["year"] == config.TARGET_YEAR]
    print(f"Saved {config.TARGETS_CSV} ({len(targets):,} rows)")
    print(f"{config.TARGET_YEAR}: {len(latest):,} counties, "
          f"{latest['landslide'].mean():.0%} landslide counties")


if __name__ == "__main__":
    main()
