"""Person A: train, evaluate and save the models.

Input : data/processed/master.csv
Output: models/model.pkl              (best regressor + classifier, used by the app)
        models/metrics.csv            (every model's test scores, for report section 5)
        models/feature_importance.csv (top factors, for the app and report section 6)

Run   : python -m src.train

Two tasks, same features:
  regression     -> predict abs_margin (how lopsided the county votes)
  classification -> predict landslide  (abs_margin > 20 points or not)
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.utils import save_model_bundle

REGRESSION_TARGET = "abs_margin"
CLASSIFICATION_TARGET = "landslide"


def load_data() -> tuple:
    """Load master.csv and pick the feature columns: every numeric column
    that isn't an ID or a target (see config.ID_COLUMNS / TARGET_COLUMNS)."""
    if not config.MASTER_CSV.exists():
        raise FileNotFoundError(f"Missing {config.MASTER_CSV}. Run python -m src.merge first.")
    master = pd.read_csv(config.MASTER_CSV, dtype={"fips": "string"})
    excluded = set(config.ID_COLUMNS) | set(config.TARGET_COLUMNS)
    feature_cols = [c for c in master.select_dtypes("number").columns if c not in excluded]
    master = master.dropna(subset=feature_cols + [REGRESSION_TARGET, CLASSIFICATION_TARGET])
    return master, feature_cols


def regression_models() -> dict:
    """Return {"name": unfitted model}.

    TODO (Person A):
      - baseline: LinearRegression (inside a Pipeline with StandardScaler)
      - RandomForestRegressor(random_state=config.RANDOM_SEED)
      - GradientBoostingRegressor(random_state=config.RANDOM_SEED)
      - tune the tree models with GridSearchCV or RandomizedSearchCV (cv=5)
    """
    raise NotImplementedError("Person A: fill in regression_models() in src/train.py")


def classification_models() -> dict:
    """Return {"name": unfitted model}.

    TODO (Person A):
      - baseline: LogisticRegression (inside a Pipeline with StandardScaler)
      - RandomForestClassifier, GradientBoostingClassifier
    """
    raise NotImplementedError("Person A: fill in classification_models() in src/train.py")


def evaluate_regression(model, X_test, y_test) -> dict:
    """TODO (Person A): return {"mae": ..., "rmse": ..., "r2": ...} on the test set."""
    raise NotImplementedError


def evaluate_classification(model, X_test, y_test) -> dict:
    """TODO (Person A): return {"accuracy": ..., "f1": ..., "roc_auc": ...} on the test set."""
    raise NotImplementedError


def feature_importance(model, X_test, y_test) -> pd.DataFrame:
    """Return columns feature, importance (largest first).

    TODO (Person A): use sklearn.inspection.permutation_importance
    (n_repeats=10, random_state=config.RANDOM_SEED).
    """
    raise NotImplementedError


def main() -> None:
    master, feature_cols = load_data()
    print(f"{len(master):,} counties, {len(feature_cols)} features: {feature_cols}")

    X = master[feature_cols]
    X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
        X, master[REGRESSION_TARGET], master[CLASSIFICATION_TARGET],
        test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED,
        stratify=master[CLASSIFICATION_TARGET],
    )

    results, fitted = [], {}
    for name, model in regression_models().items():
        model.fit(X_train, yr_train)
        fitted[("regression", name)] = model
        results.append({"task": "regression", "model": name,
                        **evaluate_regression(model, X_test, yr_test)})
    for name, model in classification_models().items():
        model.fit(X_train, yc_train)
        fitted[("classification", name)] = model
        results.append({"task": "classification", "model": name,
                        **evaluate_classification(model, X_test, yc_test)})

    metrics = pd.DataFrame(results)
    config.MODELS.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(config.METRICS_CSV, index=False)
    print(metrics.to_string(index=False))

    # Best = lowest MAE for regression, highest F1 for classification.
    best_reg = metrics[metrics["task"] == "regression"].sort_values("mae").iloc[0]["model"]
    best_clf = metrics[metrics["task"] == "classification"].sort_values("f1").iloc[-1]["model"]
    regressor = fitted[("regression", best_reg)]
    classifier = fitted[("classification", best_clf)]

    save_model_bundle(regressor, feature_cols, target=REGRESSION_TARGET,
                      model_name=best_reg, classifier=classifier, classifier_name=best_clf)
    feature_importance(regressor, X_test, yr_test).to_csv(config.FEATURE_IMPORTANCE_CSV, index=False)
    print(f"Saved {config.MODEL_PATH} (regressor: {best_reg}, classifier: {best_clf})")


if __name__ == "__main__":
    main()
