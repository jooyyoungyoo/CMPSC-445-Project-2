"""The web app.

Run locally: streamlit run app/app.py
Needs      : data/processed/master.csv and models/model.pkl (made by src/merge.py and src/train.py),
             models/feature_importance.csv and models/metrics.csv (optional extras),
             data/raw/geojson-counties-fips.json (for the map).
             Until master.csv and model.pkl exist, the app opens and says what's missing.

Tabs:
  County lookup  pick a county -> actual 2024 result, predicted polarization, how it compares
  What if?       move the feature sliders -> the model's prediction updates
  Map            every county colored by actual or predicted polarization, or the error
  About          how polarization is measured, the model's test scores, data, limits
"""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))  # lets "from src import ..." work

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.features import FEATURE_INFO  # noqa: E402
from src.utils import load_model_bundle  # noqa: E402

st.set_page_config(page_title="County Polarization Predictor", layout="wide")

# One color scale for "how lopsided", deliberately not red/blue: the app is about
# the size of the gap, not which party wins.
POLARIZATION_SCALE = "Purples"
ERROR_SCALE = "RdBu_r"


# ---------------------------------------------------------------- loading ----
# The path is passed in so the cache refreshes if a file is swapped (and for tests).

@st.cache_data
def load_master(path: str):
    if not Path(path).exists():
        return None
    master = pd.read_csv(path, dtype={"fips": "string"})
    master["county_label"] = master["county_name"].astype(str).str.title()
    master["state_label"] = master["state"].astype(str).str.title()
    return master


@st.cache_resource
def load_bundle(path: str):
    if not Path(path).exists():
        return None
    return load_model_bundle()


@st.cache_data
def load_optional_csv(path: str):
    return pd.read_csv(path) if Path(path).exists() else None


@st.cache_data
def load_geojson(path: str):
    if not Path(path).exists():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- helpers ----

def label(feature: str) -> str:
    return FEATURE_INFO.get(feature, {}).get("label", feature.replace("_", " ").capitalize())


def format_margin(margin: float) -> str:
    """12.3 -> 'R+12.3', -5.0 -> 'D+5.0' (margin = Republican % minus Democratic %)."""
    if pd.isna(margin):
        return "n/a"
    if abs(margin) < 0.05:
        return "Even"
    return f"{'R' if margin > 0 else 'D'}+{abs(margin):.1f}"


@st.cache_data
def add_predictions(master: pd.DataFrame, _bundle: dict, model_key: str) -> pd.DataFrame:
    """Add predicted_abs_margin, prediction_error and landslide_chance to every county.

    model_key identifies the bundle for the cache (Streamlit can't hash a model).
    """
    X = master[_bundle["features"]]
    scored = master.copy()
    scored["predicted_abs_margin"] = _bundle["model"].predict(X)
    scored["prediction_error"] = scored["predicted_abs_margin"] - scored["abs_margin"]
    classifier = _bundle.get("classifier")
    if classifier is not None:
        scored["landslide_chance"] = classifier.predict_proba(X)[:, 1]
    return scored


def predict_one(bundle: dict, values: dict) -> tuple:
    """Predict (abs_margin, landslide chance or None) for one set of feature values."""
    X = pd.DataFrame([values])[bundle["features"]]
    predicted = float(bundle["model"].predict(X)[0])
    classifier = bundle.get("classifier")
    chance = float(classifier.predict_proba(X)[0, 1]) if classifier is not None else None
    return predicted, chance


def default_state(master: pd.DataFrame) -> str:
    home = master.loc[master["fips"].str[:2] == config.DEFAULT_APP_STATE_FIPS, "state_label"]
    return home.iloc[0] if len(home) else sorted(master["state_label"].unique())[0]


def pick_county(master: pd.DataFrame) -> pd.Series:
    """State + county pickers. The choice is shared with the What if? tab."""
    states = sorted(master["state_label"].unique())
    left, right = st.columns(2)
    state = left.selectbox("State", states, index=states.index(default_state(master)), key="state")
    in_state = master[master["state_label"] == state].sort_values("county_label")
    # One key per state, so switching states never keeps a county from the old state.
    fips = right.selectbox("County", in_state["fips"].tolist(), key=f"county_{state}",
                           format_func=lambda f: in_state.set_index("fips").at[f, "county_label"])
    return master.set_index("fips").loc[fips].rename(fips)


# ------------------------------------------------------------------ pages ----

def page_county_lookup(scored: pd.DataFrame, bundle: dict, importance) -> None:
    st.subheader("Look up a county")
    row = pick_county(scored)
    st.session_state["whatif_fips"] = row.name

    actual, predicted = row["abs_margin"], row["predicted_abs_margin"]
    cols = st.columns(4)
    cols[0].metric("2024 result", format_margin(row["margin"]),
                   help="Republican % minus Democratic %. R+10 means Republicans won by 10 points.")
    cols[1].metric("Actual polarization", f"{actual:.1f} pts",
                   help="How lopsided the vote was: the winning margin in points, ignoring which party won.")
    cols[2].metric("Predicted polarization", f"{predicted:.1f} pts", delta=f"{predicted - actual:+.1f} vs actual",
                   delta_color="off", help="What the model predicts from the county's demographics alone.")
    if "landslide_chance" in row:
        cols[3].metric("Landslide chance", f"{row['landslide_chance']:.0%}",
                       help=f"Model's probability that the margin is over {config.LANDSLIDE_THRESHOLD:.0f} points.")
    status = "a landslide county" if row["landslide"] == 1 else "not a landslide county"
    st.caption(f"{row['county_label']}, {row['state_label']} was {status} in 2024 "
               f"(threshold: {config.LANDSLIDE_THRESHOLD:.0f} points).")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**How this county compares with every other county**")
        rows = []
        for feature in bundle["features"]:
            values = scored[feature]
            rows.append({
                "Factor": label(feature),
                "This county": round(float(row[feature]), 1),
                "U.S. median": round(float(values.median()), 1),
                "Percentile": f"{(values < row[feature]).mean():.0%}",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Percentile = share of counties with a lower value.")
    with right:
        st.markdown("**What the model relies on most (all counties)**")
        if importance is None:
            st.info("Waiting on models/feature_importance.csv (made by src/train.py).")
        else:
            top = importance.head(10).assign(Factor=lambda d: d["feature"].map(label))
            fig = px.bar(top.iloc[::-1], x="importance", y="Factor", orientation="h",
                         labels={"importance": "Importance (drop in accuracy when shuffled)", "Factor": ""})
            fig.update_layout(height=360, margin=dict(l=0, r=10, t=10, b=0))
            st.plotly_chart(fig, width="stretch")


def page_what_if(scored: pd.DataFrame, bundle: dict) -> None:
    st.subheader("What if?")
    fips = st.session_state.get("whatif_fips", scored["fips"].iloc[0])
    row = scored.set_index("fips").loc[fips]
    st.write(f"Starting from **{row['county_label']}, {row['state_label']}** (change it in County lookup). "
             "Move a slider to see how the model's prediction responds.")

    values = {}
    left, right = st.columns(2)
    for i, feature in enumerate(bundle["features"]):
        low, high = float(scored[feature].min()), float(scored[feature].max())
        is_whole = feature == "rucc_2023"
        step = 1.0 if is_whole else max(round((high - low) / 200, 2), 0.01)
        column = left if i % 2 == 0 else right
        values[feature] = column.slider(
            label(feature), min_value=low, max_value=high, value=float(row[feature]), step=step,
            key=f"whatif_{fips}_{feature}", help=FEATURE_INFO.get(feature, {}).get("unit"))

    predicted, chance = predict_one(bundle, values)
    baseline = float(row["predicted_abs_margin"])
    cols = st.columns(3)
    cols[0].metric("Predicted polarization", f"{predicted:.1f} pts",
                   delta=f"{predicted - baseline:+.1f} vs this county", delta_color="off")
    if chance is not None:
        cols[1].metric("Landslide chance", f"{chance:.0%}")
    cols[2].metric("Actual 2024 polarization", f"{row['abs_margin']:.1f} pts")
    st.caption("This shows the pattern the model learned across counties. It is not a forecast of what "
               "would happen if a real county changed: correlation is not causation.")


def page_map(scored: pd.DataFrame, geojson) -> None:
    st.subheader("Map")
    if geojson is None:
        st.info("Missing data/raw/geojson-counties-fips.json (see data/raw/README.md).")
        return
    options = {"Actual polarization (pts)": ("abs_margin", POLARIZATION_SCALE),
               "Predicted polarization (pts)": ("predicted_abs_margin", POLARIZATION_SCALE),
               "Prediction error (predicted - actual, pts)": ("prediction_error", ERROR_SCALE)}
    left, right = st.columns(2)
    choice = left.radio("Color counties by", list(options), horizontal=False)
    states = ["All states"] + sorted(scored["state_label"].unique())
    area = right.selectbox("Area", states, index=states.index(default_state(scored)))

    column, scale = options[choice]
    data = scored if area == "All states" else scored[scored["state_label"] == area]
    data = data.assign(result=data["margin"].map(format_margin))
    extra = {"color_continuous_midpoint": 0} if column == "prediction_error" else {}
    fig = px.choropleth(
        data, geojson=geojson, locations="fips", color=column, color_continuous_scale=scale,
        hover_name="county_label",
        hover_data={"fips": False, "state_label": True, "result": True, column: ":.1f"},
        labels={column: choice, "state_label": "State", "result": "2024 result"}, **extra)
    if area == "All states":
        fig.update_geos(scope="usa")
    else:
        fig.update_geos(fitbounds="locations", visible=False)
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Showing {len(data):,} counties. Alaska and Connecticut are not included "
               "(their election and Census areas don't line up with counties).")


def page_about(bundle: dict, metrics) -> None:
    st.subheader("About the model")
    st.markdown(
        f"""
**What "polarization" means here.** For each county we take the 2024 presidential result and
measure how lopsided it was: the winning margin in percentage points, ignoring which party won
(`abs_margin` = |Republican % − Democratic %|). A county with a margin over
{config.LANDSLIDE_THRESHOLD:.0f} points counts as a *landslide county*.

**What the model does.** It predicts that margin from the county's demographics alone:
education, income, poverty, jobs, population size and growth, migration and how rural it is.
A second model predicts the chance the county is a landslide county.
"""
    )
    st.markdown(f"**Models used:** polarization = `{bundle.get('model_name', 'n/a')}`, "
                f"landslide = `{bundle.get('classifier_name', 'n/a')}`")
    if metrics is not None:
        st.markdown("**Test-set scores** (counties the models never saw while training)")
        st.dataframe(metrics.round(3), hide_index=True, width="stretch")

    st.markdown("**Features**")
    st.dataframe(pd.DataFrame([{"Feature": info["label"], "Unit": info["unit"], "Source": info["source"],
                                "Why it's included": info["why"]}
                               for name, info in FEATURE_INFO.items() if name in bundle["features"]]),
                 hide_index=True, width="stretch")

    st.markdown(
        """
**Data.** Election results: MIT Election Data and Science Lab, County Presidential Election Returns
2000-2024. Demographics: USDA Economic Research Service county-level data sets and Rural-Urban
Continuum Codes 2023. County shapes: Plotly's county GeoJSON.

**Limits.**
- The model finds patterns, not causes. A factor that predicts lopsided voting doesn't create it.
- Counties are not people: a county's averages say nothing certain about any one voter.
- The features leave out things known to matter (such as religion and race), so part of the
  pattern is missing.
- Alaska and Connecticut are left out because their reporting areas don't match counties.
"""
    )


# ------------------------------------------------------------------- main ----

def main() -> None:
    st.title("County Polarization Predictor")
    st.caption("How lopsided was each U.S. county's 2024 presidential vote, and what predicts it? "
               "CMPSC 445 Project 2.")

    master = load_master(str(config.MASTER_CSV))
    bundle = load_bundle(str(config.MODEL_PATH))
    missing = [str(path.relative_to(config.ROOT))
               for path, loaded in [(config.MASTER_CSV, master), (config.MODEL_PATH, bundle)]
               if loaded is None]
    if missing:
        st.info(f"Waiting on {' and '.join(missing)}. Run the pipeline in the README, then refresh.")
        return

    scored = add_predictions(master, bundle, str(config.MODEL_PATH.stat().st_mtime))
    importance = load_optional_csv(str(config.FEATURE_IMPORTANCE_CSV))
    metrics = load_optional_csv(str(config.METRICS_CSV))
    geojson = load_geojson(str(config.RAW_FILES["county_geojson"]))

    lookup, what_if, county_map, about = st.tabs(["County lookup", "What if?", "Map", "About the model"])
    with lookup:
        page_county_lookup(scored, bundle, importance)
    with what_if:
        page_what_if(scored, bundle)
    with county_map:
        page_map(scored, geojson)
    with about:
        page_about(bundle, metrics)


main()
