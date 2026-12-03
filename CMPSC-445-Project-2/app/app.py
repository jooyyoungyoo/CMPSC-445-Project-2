"""Person B: the web app.

Run locally: streamlit run app/app.py
Needs      : data/processed/master.csv and models/model.pkl (made by Person A's scripts).
             Until they exist the app still opens and says what's missing, so you
             can build the layout first.
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))  # lets "from src import ..." work

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.utils import load_model_bundle  # noqa: E402

st.set_page_config(page_title="County Polarization Predictor", layout="wide")


@st.cache_data
def load_master():
    if not config.MASTER_CSV.exists():
        return None
    return pd.read_csv(config.MASTER_CSV, dtype={"fips": "string"})


@st.cache_resource
def load_bundle():
    if not config.MODEL_PATH.exists():
        return None
    return load_model_bundle()


@st.cache_data
def load_importance():
    if not config.FEATURE_IMPORTANCE_CSV.exists():
        return None
    return pd.read_csv(config.FEATURE_IMPORTANCE_CSV)


def show_missing_inputs(master, bundle) -> None:
    missing = [str(path.relative_to(config.ROOT))
               for path, loaded in [(config.MASTER_CSV, master), (config.MODEL_PATH, bundle)]
               if loaded is None]
    if missing:
        st.info(f"Waiting on {' and '.join(missing)}. Run the pipeline in the README, then refresh.")


def page_county_lookup(master, bundle, importance) -> None:
    st.subheader("Look up a county")
    if master is None or bundle is None:
        return
    # TODO (Person B):
    #  - state selector (default Pennsylvania: config.DEFAULT_APP_STATE_FIPS) + county selector
    #  - actual 2024 margin next to the model's prediction:
    #      row = master[master["fips"] == fips]
    #      predicted = bundle["model"].predict(row[bundle["features"]])[0]
    #  - the county's feature values + the top factors from `importance`
    st.write("TODO: county lookup")


def page_what_if(master, bundle) -> None:
    st.subheader("What if?")
    if master is None or bundle is None:
        return
    # TODO (Person B):
    #  - one st.slider per column in bundle["features"]: range = min..max in master, default = median
    #  - values = pd.DataFrame([slider_values])[bundle["features"]]
    #  - predicted margin   = bundle["model"].predict(values)[0]
    #  - landslide chance   = bundle["classifier"].predict_proba(values)[0, 1]
    st.write("TODO: what-if sliders")


def page_map(master) -> None:
    st.subheader("Map")
    if master is None:
        return
    # TODO (Person B): county map colored by abs_margin
    #  import json, plotly.express as px
    #  counties = json.loads(config.RAW_FILES["county_geojson"].read_text())
    #  fig = px.choropleth(master, geojson=counties, locations="fips", color="abs_margin", scope="usa")
    #  st.plotly_chart(fig, use_container_width=True)
    st.write("TODO: map")


def page_about(bundle) -> None:
    st.subheader("About the model")
    # TODO (Person B): which models won (bundle["model_name"], bundle["classifier_name"]),
    # test scores from models/metrics.csv, how polarization is measured, data sources,
    # and the limits (correlation, not causation).
    st.write("TODO: about")


def main() -> None:
    st.title("County Polarization Predictor")
    st.caption("How lopsided was each U.S. county's 2024 presidential vote, and what predicts it? "
               "CMPSC 445 Project 2.")
    master, bundle, importance = load_master(), load_bundle(), load_importance()
    show_missing_inputs(master, bundle)

    lookup, what_if, county_map, about = st.tabs(["County lookup", "What if?", "Map", "About the model"])
    with lookup:
        page_county_lookup(master, bundle, importance)
    with what_if:
        page_what_if(master, bundle)
    with county_map:
        page_map(master)
    with about:
        page_about(bundle)


main()
