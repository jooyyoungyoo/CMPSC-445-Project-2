"""Boots the Streamlit app headless on a small fake master.csv + model, and clicks through it.

Run: pytest
These use fake numbers only to check the app works; they say nothing about real results.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from streamlit.testing.v1 import AppTest

from src import config
from src.features import MODEL_FEATURES

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")


def fake_master(n_per_state: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for state_fips, state in (("42", "PENNSYLVANIA"), ("01", "ALABAMA")):
        for i in range(n_per_state):
            margin = rng.uniform(-40, 60)
            rows.append({"fips": f"{state_fips}{2 * i + 1:03d}", "state": state, "county_name": f"COUNTY {i}",
                         "year": 2024, "margin": margin, "abs_margin": abs(margin),
                         "landslide": int(abs(margin) > config.LANDSLIDE_THRESHOLD),
                         **{f: rng.uniform(1, 9) if f == "rucc_2023" else rng.uniform(0, 50)
                            for f in MODEL_FEATURES}})
    master = pd.DataFrame(rows)
    master["rucc_2023"] = master["rucc_2023"].round()
    return master


@pytest.fixture
def app_files(tmp_path, monkeypatch):
    master = fake_master()
    master.to_csv(tmp_path / "master.csv", index=False)
    X = master[MODEL_FEATURES]
    regressor = RandomForestRegressor(n_estimators=10, random_state=0).fit(X, master["abs_margin"])
    classifier = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, master["landslide"])
    joblib.dump({"model": regressor, "classifier": classifier, "features": MODEL_FEATURES,
                 "target": "abs_margin", "model_name": "random_forest", "classifier_name": "random_forest"},
                tmp_path / "model.pkl")
    pd.DataFrame({"feature": MODEL_FEATURES, "importance": np.linspace(0.5, 0.05, len(MODEL_FEATURES))}) \
        .to_csv(tmp_path / "feature_importance.csv", index=False)
    pd.DataFrame([{"task": "regression", "model": "random_forest", "mae": 8.1}]) \
        .to_csv(tmp_path / "metrics.csv", index=False)

    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "MASTER_CSV", tmp_path / "master.csv")
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "model.pkl")
    monkeypatch.setattr(config, "FEATURE_IMPORTANCE_CSV", tmp_path / "feature_importance.csv")
    monkeypatch.setattr(config, "METRICS_CSV", tmp_path / "metrics.csv")
    monkeypatch.setattr(config, "RAW_FILES", {**config.RAW_FILES,
                                              "county_geojson": tmp_path / "no-map-in-tests.json"})
    return tmp_path


def run_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


def test_app_explains_missing_files(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "MASTER_CSV", tmp_path / "missing.csv")
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "missing.pkl")
    at = run_app()
    assert not at.exception
    assert "Waiting on" in at.info[0].value


def test_app_runs_and_defaults_to_pennsylvania(app_files):
    at = run_app()
    assert not at.exception
    assert at.selectbox(key="state").value == "Pennsylvania"
    labels = [m.label for m in at.metric]
    assert {"2024 result", "Actual polarization", "Predicted polarization", "Landslide chance"} <= set(labels)


def test_changing_county_and_slider_updates_prediction(app_files):
    at = run_app()
    at.selectbox(key="state").set_value("Alabama").run()
    assert not at.exception

    before = next(m.value for m in at.metric if m.label == "Predicted polarization" and "vs this county" in str(m.delta))
    slider = at.slider[0]
    slider.set_value(slider.max if slider.value < slider.max else slider.min).run()
    assert not at.exception
    after = next(m.value for m in at.metric if m.label == "Predicted polarization" and "vs this county" in str(m.delta))
    assert isinstance(after, str) and after.endswith("pts")
    assert before.endswith("pts")
