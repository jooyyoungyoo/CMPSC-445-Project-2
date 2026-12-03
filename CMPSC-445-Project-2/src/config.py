"""Project-wide paths and settings.

Import from here instead of hard-coding paths, so every script (and the app)
reads and writes the same files:

    from src import config
    df = pd.read_csv(config.MASTER_CSV)
"""
from pathlib import Path

# --- Folders ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "report" / "figures"

# --- Raw files ----------------------------------------------------------------
# Save each download under exactly these names (see data/raw/README.md).
RAW_FILES = {
    "election": DATA_RAW / "countypres_2000-2024.csv",          # Person A
    "education": DATA_RAW / "education.csv",                     # Person B
    "unemployment_income": DATA_RAW / "unemployment_income.csv", # Person B
    "poverty": DATA_RAW / "poverty.csv",                         # Person B
    "population": DATA_RAW / "population.csv",                   # Person B
    "rucc": DATA_RAW / "rucc_2023.csv",                          # Person B
    "county_geojson": DATA_RAW / "geojson-counties-fips.json",   # Person B (app map)
}

# --- Processed files: the handoff contract between Person A and Person B -----
TARGETS_CSV = DATA_PROCESSED / "targets.csv"    # Person A: fips, year, target columns
FEATURES_CSV = DATA_PROCESSED / "features.csv"  # Person B: fips + one column per feature
MASTER_CSV = DATA_PROCESSED / "master.csv"      # Person A: targets + features joined on fips

# --- Model files ---------------------------------------------------------------
# model.pkl holds a dict saved with src.utils.save_model_bundle:
#   {"model": fitted estimator, "features": [column names in order], "target": "abs_margin", ...}
MODEL_PATH = MODELS / "model.pkl"                            # Person A -> Person B (app)
FEATURE_IMPORTANCE_CSV = MODELS / "feature_importance.csv"   # Person A -> Person B (app)
METRICS_CSV = MODELS / "metrics.csv"                         # Person A (report section 5)

# --- Settings ------------------------------------------------------------------
TARGET_YEAR = 2024          # election the main model predicts
SHIFT_FROM_YEAR = 2016      # for the optional shift_16_24 target
LANDSLIDE_THRESHOLD = 20.0  # percentage points; abs_margin above this = landslide county

# Alaska (02) reports votes by legislative district, not county.
# Connecticut (09) switched to planning regions in Census data from 2022.
EXCLUDED_STATE_FIPS = {"02", "09"}

ID_COLUMNS = ["fips", "state", "county_name"]
TARGET_COLUMNS = ["year", "rep_pct", "dem_pct", "margin", "abs_margin", "landslide", "shift_16_24"]

RANDOM_SEED = 42
TEST_SIZE = 0.2
DEFAULT_APP_STATE_FIPS = "42"  # Pennsylvania
