"""Person A: join targets.csv (Person A) and features.csv (Person B) into master.csv.

Inputs: data/processed/targets.csv, data/processed/features.csv
Output: data/processed/master.csv  (one row per county for config.TARGET_YEAR)

Run   : python -m src.merge
"""
import pandas as pd

from src import config
from src.utils import check_one_row_per_county, normalize_fips


def load_processed(path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run the script that makes it first (see README).")
    df = pd.read_csv(path, dtype={"fips": "string"})
    df["fips"] = normalize_fips(df["fips"])
    return df


def main() -> None:
    targets = load_processed(config.TARGETS_CSV)
    features = load_processed(config.FEATURES_CSV)

    targets = targets[targets["year"] == config.TARGET_YEAR]
    check_one_row_per_county(targets, "targets")
    check_one_row_per_county(features, "features")

    master = targets.merge(features, on="fips", how="inner", validate="one_to_one")

    # Report counties lost in the join so nothing disappears silently.
    only_targets = sorted(set(targets["fips"]) - set(features["fips"]))
    only_features = sorted(set(features["fips"]) - set(targets["fips"]))
    print(f"targets: {len(targets):,}  features: {len(features):,}  master: {len(master):,}")
    if only_targets:
        print(f"{len(only_targets)} counties have votes but no features, e.g. {only_targets[:5]}")
    if only_features:
        print(f"{len(only_features)} counties have features but no votes, e.g. {only_features[:5]}")

    master.to_csv(config.MASTER_CSV, index=False)
    print(f"Saved {config.MASTER_CSV}")


if __name__ == "__main__":
    main()
