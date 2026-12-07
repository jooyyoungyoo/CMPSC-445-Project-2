"""Person A: clean the MIT county presidential returns and build the target columns.

Input : data/raw/countypres_2000-2024.csv
Output: data/processed/targets.csv  (one row per county per election year)
        report/figures/landslide_trend.csv and .png  (polarization over time, report section 6)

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
import matplotlib
matplotlib.use("Agg")  # save charts to files without opening a window
import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.utils import drop_excluded_states, is_county_fips, normalize_fips, read_csv_any_encoding

TREND_CSV = config.FIGURES / "landslide_trend.csv"
TREND_PNG = config.FIGURES / "landslide_trend.png"

# Rows that aren't real candidates (summary rows and bad ballots).
# Counting them would double some counties' vote totals.
NOT_CANDIDATES = ["TOTAL VOTES CAST", "UNDERVOTES", "OVERVOTES", "SPOILED"]


def load_returns() -> pd.DataFrame:
    """Load the raw MIT file and add a clean "fips" column."""
    df = read_csv_any_encoding(config.RAW_FILES["election"], dtype={"county_fips": "string"})
    df["fips"] = normalize_fips(df["county_fips"])
    df = df.dropna(subset=["fips"])

    # Shannon County, SD was renamed Oglala Lakota in 2015 (new code 46102).
    # Use the new code so it matches the USDA files.
    df.loc[df["fips"] == "46113", "fips"] = "46102"

    # Keep only normal 5-digit county codes
    # (drops things like Kansas City, MO, which uses 2938000)
    is_five_digits = df["fips"].str.len() == 5
    df = df[is_five_digits]
    df = df[is_county_fips(df["fips"])]

    # Drop summary and invalid-ballot rows so only real candidate votes are added up
    candidate = df["candidate"].astype(str).str.strip().str.upper()
    df = df[~candidate.isin(NOT_CANDIDATES)]

    return drop_excluded_states(df)


def pick_vote_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Pick which rows to add up for each county and year.

    From 2020 on, some counties split votes by method (ABSENTEE, ELECTION DAY, ...).
    If a county has a TOTAL row, use only that. If not, use all its mode rows.
    """
    df = df.copy()

    # Clean up the mode column. A blank mode means the row is already the total.
    df["mode"] = df["mode"].fillna("TOTAL").astype(str).str.strip().str.upper()
    df.loc[df["mode"] == "", "mode"] = "TOTAL"

    # Find every county + year that has at least one TOTAL row
    total_rows = df[df["mode"] == "TOTAL"]
    has_total = total_rows[["fips", "year"]].drop_duplicates()
    has_total["has_total"] = True

    df = df.merge(has_total, on=["fips", "year"], how="left")
    df["has_total"] = df["has_total"] == True  # missing -> False

    use_total_row = df["has_total"] & (df["mode"] == "TOTAL")
    use_mode_row = ~df["has_total"]
    return df[use_total_row | use_mode_row]


def county_party_votes(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per fips + year + party with that party's total votes,
    plus the county's total votes (all candidates, all parties)."""
    rows = pick_vote_rows(df)
    rows["party"] = rows["party"].fillna("OTHER").astype(str).str.strip().str.upper()
    rows["candidatevotes"] = pd.to_numeric(rows["candidatevotes"], errors="coerce").fillna(0)

    # votes for each party in each county and year
    party_votes = rows.groupby(["fips", "year", "party"], as_index=False)["candidatevotes"].sum()
    party_votes = party_votes.rename(columns={"candidatevotes": "party_votes"})

    # all votes cast in each county and year
    total_votes = rows.groupby(["fips", "year"], as_index=False)["candidatevotes"].sum()
    total_votes = total_votes.rename(columns={"candidatevotes": "total_votes"})

    # state and county names (same on every row of a county)
    names = rows.groupby(["fips", "year"], as_index=False)[["state", "county_name"]].first()

    votes = party_votes.merge(total_votes, on=["fips", "year"])
    votes = votes.merge(names, on=["fips", "year"])
    return votes


def build_targets(votes: pd.DataFrame) -> pd.DataFrame:
    """Turn party votes into one row per county per year with the target columns."""
    # one row per county + year to start from
    targets = votes[["fips", "year", "state", "county_name", "total_votes"]].drop_duplicates()

    # add Republican and Democratic votes as their own columns
    for party, column in [("REPUBLICAN", "rep_votes"), ("DEMOCRAT", "dem_votes")]:
        party_rows = votes[votes["party"] == party][["fips", "year", "party_votes"]]
        party_rows = party_rows.rename(columns={"party_votes": column})
        targets = targets.merge(party_rows, on=["fips", "year"], how="left")
        targets[column] = targets[column].fillna(0)

    # skip counties with no votes recorded (avoids dividing by zero)
    targets = targets[targets["total_votes"] > 0].copy()

    targets["rep_pct"] = targets["rep_votes"] / targets["total_votes"] * 100
    targets["dem_pct"] = targets["dem_votes"] / targets["total_votes"] * 100
    targets["margin"] = targets["rep_pct"] - targets["dem_pct"]
    targets["abs_margin"] = targets["margin"].abs()
    targets["landslide"] = (targets["abs_margin"] > config.LANDSLIDE_THRESHOLD).astype(int)

    keep = ["fips", "state", "county_name", "year", "rep_pct", "dem_pct",
            "margin", "abs_margin", "landslide"]
    targets = targets[keep].sort_values(["year", "fips"]).reset_index(drop=True)
    return targets


def add_shift(targets: pd.DataFrame) -> pd.DataFrame:
    """Add shift_16_24 = margin(2024) - margin(2016) to each 2024 row.
    Positive means the county moved toward Republicans. Never used as a feature."""
    old = targets[targets["year"] == config.SHIFT_FROM_YEAR][["fips", "margin"]]
    old = old.rename(columns={"margin": "old_margin"})

    targets = targets.merge(old, on="fips", how="left")
    targets["shift_16_24"] = float("nan")
    is_target_year = targets["year"] == config.TARGET_YEAR
    targets.loc[is_target_year, "shift_16_24"] = (
        targets.loc[is_target_year, "margin"] - targets.loc[is_target_year, "old_margin"]
    )
    targets = targets.drop(columns=["old_margin"])
    return targets


def landslide_trend(targets: pd.DataFrame) -> pd.DataFrame:
    """% of landslide counties and average margin for each year (report section 6)."""
    by_year = targets.groupby("year")

    trend = pd.DataFrame()
    trend["counties"] = by_year["fips"].count()
    trend["landslide_pct"] = by_year["landslide"].mean() * 100
    trend["avg_abs_margin"] = by_year["abs_margin"].mean()
    trend = trend.reset_index()
    return trend


def plot_landslide_trend(trend: pd.DataFrame) -> None:
    """Line chart of the % of landslide counties per election."""
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(trend["year"], trend["landslide_pct"], marker="o", color="#2563eb")
    ax.set_xticks(list(trend["year"]))
    ax.set_ylim(0, 100)
    ax.set_xlabel("Election year")
    ax.set_ylabel("% of counties")
    ax.set_title(f"Counties won by more than {config.LANDSLIDE_THRESHOLD:.0f} points")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(TREND_PNG, dpi=150)
    plt.close(fig)


def main() -> None:
    returns = load_returns()
    print(f"Loaded {len(returns):,} raw rows for {returns['fips'].nunique():,} counties")

    votes = county_party_votes(returns)
    targets = add_shift(build_targets(votes))

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    targets.to_csv(config.TARGETS_CSV, index=False)
    print(f"Saved {config.TARGETS_CSV} ({len(targets):,} rows)")

    # every year should have about 3,100 counties
    trend = landslide_trend(targets)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    trend.round(2).to_csv(TREND_CSV, index=False)
    plot_landslide_trend(trend)
    print("\nCounties and landslide share by year:")
    print(trend.round(1).to_string(index=False))
    print(f"Saved {TREND_CSV} and {TREND_PNG}")

    latest = targets[targets["year"] == config.TARGET_YEAR]
    print(f"\n{config.TARGET_YEAR}: {len(latest):,} counties, "
          f"{latest['landslide'].mean():.0%} landslide counties")


if __name__ == "__main__":
    main()
