"""Person A: train, evaluate and save the models.

Input : data/processed/master.csv
Output: models/model.pkl              (best regressor + classifier, used by the app)
        models/metrics.csv            (every model's test scores, for report section 5)
        models/best_params.csv        (settings grid search picked, for report section 5)
        models/feature_importance.csv (top factors, for the app and report section 6)
        report/figures/feature_importance.png, predicted_vs_actual.png

Run   : python -m src.train

Two tasks, same features:
  regression     -> predict abs_margin (how lopsided the county votes)
  classification -> predict landslide  (abs_margin > 20 points or not)

Steps: 80/20 split -> baselines -> Random Forest and Gradient Boosting tuned with
5-fold GridSearchCV -> test scores -> permutation importance.
"""
import matplotlib
matplotlib.use("Agg")  # save charts to files without opening a window
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.utils import save_model_bundle

REGRESSION_TARGET = "abs_margin"
CLASSIFICATION_TARGET = "landslide"

BEST_PARAMS_CSV = config.MODELS / "best_params.csv"
IMPORTANCE_PNG = config.FIGURES / "feature_importance.png"
PRED_VS_ACTUAL_PNG = config.FIGURES / "predicted_vs_actual.png"


def load_data() -> tuple:
    """Load master.csv and pick the feature columns: every numeric column
    that isn't an ID or a target (see config.ID_COLUMNS / TARGET_COLUMNS)."""
    if not config.MASTER_CSV.exists():
        raise FileNotFoundError(f"Missing {config.MASTER_CSV}. Run python -m src.merge first.")
    master = pd.read_csv(config.MASTER_CSV, dtype={"fips": "string"})

    excluded = config.ID_COLUMNS + config.TARGET_COLUMNS
    feature_cols = []
    for column in master.select_dtypes("number").columns:
        if column not in excluded:
            feature_cols.append(column)

    master = master.dropna(subset=feature_cols + [REGRESSION_TARGET, CLASSIFICATION_TARGET])
    return master, feature_cols


def regression_models() -> dict:
    """Return {"name": unfitted model} for predicting abs_margin."""
    models = {}

    # baseline: linear regression on scaled features
    models["linear_regression"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])

    # random forest (bagging): lots of trees averaged together
    forest_grid = {
        "n_estimators": [200, 400],
        "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 5],
    }
    models["random_forest"] = GridSearchCV(
        RandomForestRegressor(random_state=config.RANDOM_SEED),
        forest_grid, cv=5, scoring="neg_mean_absolute_error", n_jobs=-1,
    )

    # gradient boosting: small trees added one by one, each fixing the last one's errors
    boosting_grid = {
        "n_estimators": [100, 300],
        "learning_rate": [0.05, 0.1],
        "max_depth": [2, 3, 4],
    }
    models["gradient_boosting"] = GridSearchCV(
        GradientBoostingRegressor(random_state=config.RANDOM_SEED),
        boosting_grid, cv=5, scoring="neg_mean_absolute_error", n_jobs=-1,
    )
    return models


def classification_models() -> dict:
    """Return {"name": unfitted model} for predicting landslide (0 or 1)."""
    models = {}

    # baseline: logistic regression (needs scaled features)
    models["logistic_regression"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ])

    forest_grid = {
        "n_estimators": [200, 400],
        "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 5],
    }
    models["random_forest"] = GridSearchCV(
        RandomForestClassifier(random_state=config.RANDOM_SEED),
        forest_grid, cv=5, scoring="f1", n_jobs=-1,
    )

    boosting_grid = {
        "n_estimators": [100, 300],
        "learning_rate": [0.05, 0.1],
        "max_depth": [2, 3, 4],
    }
    models["gradient_boosting"] = GridSearchCV(
        GradientBoostingClassifier(random_state=config.RANDOM_SEED),
        boosting_grid, cv=5, scoring="f1", n_jobs=-1,
    )
    return models


def fit_model(model, X_train, y_train):
    """Fit a model. For a grid search, return the best model and its settings."""
    model.fit(X_train, y_train)
    if isinstance(model, GridSearchCV):
        return model.best_estimator_, model.best_params_
    return model, {}


def evaluate_regression(model, X_test, y_test) -> dict:
    """MAE, RMSE and R2 on the test set (all in percentage points except R2)."""
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)
    return {"mae": mae, "rmse": rmse, "r2": r2}


def evaluate_classification(model, X_test, y_test) -> dict:
    """Accuracy, F1 and ROC-AUC on the test set (landslide = 1 is the positive class)."""
    predictions = model.predict(X_test)
    chance_of_landslide = model.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    roc_auc = roc_auc_score(y_test, chance_of_landslide)
    return {"accuracy": accuracy, "f1": f1, "roc_auc": roc_auc}


def majority_class_scores(y_train, y_test) -> dict:
    """Scores for always guessing the most common class. Real models need to beat this."""
    most_common = int(y_train.mode()[0])
    guesses = pd.Series(most_common, index=y_test.index)
    accuracy = accuracy_score(y_test, guesses)
    f1 = f1_score(y_test, guesses, zero_division=0)
    return {"accuracy": accuracy, "f1": f1, "roc_auc": 0.5}


def feature_importance(model, X_test, y_test) -> pd.DataFrame:
    """Shuffle one feature at a time and see how much the test score drops.
    Returns feature, importance, importance_std (biggest first)."""
    result = permutation_importance(model, X_test, y_test, n_repeats=10,
                                    random_state=config.RANDOM_SEED, n_jobs=-1)
    importance = pd.DataFrame({
        "feature": list(X_test.columns),
        "importance": result.importances_mean,
        "importance_std": result.importances_std,
    })
    importance = importance.sort_values("importance", ascending=False).reset_index(drop=True)
    return importance


def plot_feature_importance(importance: pd.DataFrame) -> None:
    """Horizontal bar chart, most important feature on top."""
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    # smallest first, so the biggest bar ends up at the top
    smallest_first = importance.sort_values("importance")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(smallest_first["feature"], smallest_first["importance"],
            xerr=smallest_first["importance_std"], color="#2563eb")
    ax.set_xlabel("Drop in R² when the feature is shuffled")
    ax.set_title("Permutation importance (best regression model)")
    fig.tight_layout()
    fig.savefig(IMPORTANCE_PNG, dpi=150)
    plt.close(fig)


def plot_predicted_vs_actual(model, X_test, y_test) -> None:
    """Scatter of predicted vs. actual abs_margin; points on the line are perfect."""
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    predictions = model.predict(X_test)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_test, predictions, s=8, alpha=0.4, color="#2563eb")
    top = max(y_test.max(), predictions.max())
    ax.plot([0, top], [0, top], color="gray", linestyle="--")
    ax.set_xlabel("Actual abs_margin (points)")
    ax.set_ylabel("Predicted abs_margin (points)")
    ax.set_title("Test set: predicted vs. actual")
    fig.tight_layout()
    fig.savefig(PRED_VS_ACTUAL_PNG, dpi=150)
    plt.close(fig)


def main() -> None:
    master, feature_cols = load_data()
    print(f"{len(master):,} counties, {len(feature_cols)} features: {feature_cols}")
    landslide_share = master[CLASSIFICATION_TARGET].mean()
    print(f"Landslide counties: {landslide_share:.0%}")

    # 80/20 split. Stratify keeps the same landslide share in train and test.
    X = master[feature_cols]
    X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
        X, master[REGRESSION_TARGET], master[CLASSIFICATION_TARGET],
        test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED,
        stratify=master[CLASSIFICATION_TARGET],
    )
    print(f"Train: {len(X_train):,} counties, test: {len(X_test):,} counties")

    results = []      # one row of test scores per model
    best_params = []  # settings grid search picked
    fitted = {}       # (task, name) -> fitted model

    for name, model in regression_models().items():
        print(f"Training regression: {name} ...")
        fitted_model, params = fit_model(model, X_train, yr_train)
        fitted[("regression", name)] = fitted_model
        scores = evaluate_regression(fitted_model, X_test, yr_test)
        row = {"task": "regression", "model": name}
        row.update(scores)
        results.append(row)
        for setting, value in params.items():
            best_params.append({"task": "regression", "model": name,
                                "setting": setting, "value": value})

    # Baseline row so the report can show what "no skill" looks like
    row = {"task": "classification", "model": "majority_class"}
    row.update(majority_class_scores(yc_train, yc_test))
    results.append(row)

    for name, model in classification_models().items():
        print(f"Training classification: {name} ...")
        fitted_model, params = fit_model(model, X_train, yc_train)
        fitted[("classification", name)] = fitted_model
        scores = evaluate_classification(fitted_model, X_test, yc_test)
        row = {"task": "classification", "model": name}
        row.update(scores)
        results.append(row)
        for setting, value in params.items():
            best_params.append({"task": "classification", "model": name,
                                "setting": setting, "value": value})

    metrics = pd.DataFrame(results)
    config.MODELS.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(config.METRICS_CSV, index=False)
    pd.DataFrame(best_params).to_csv(BEST_PARAMS_CSV, index=False)
    print("\nTest set results:")
    print(metrics.round(3).to_string(index=False))

    # best = lowest MAE for regression, highest F1 for classification
    # (skip the majority-class row since it's not a real model)
    regression_rows = metrics[metrics["task"] == "regression"]
    best_reg = regression_rows.sort_values("mae").iloc[0]["model"]
    classification_rows = metrics[(metrics["task"] == "classification")
                                  & (metrics["model"] != "majority_class")]
    best_clf = classification_rows.sort_values("f1").iloc[-1]["model"]
    regressor = fitted[("regression", best_reg)]
    classifier = fitted[("classification", best_clf)]

    save_model_bundle(regressor, feature_cols, target=REGRESSION_TARGET,
                      model_name=best_reg, classifier=classifier, classifier_name=best_clf)

    importance = feature_importance(regressor, X_test, yr_test)
    importance.to_csv(config.FEATURE_IMPORTANCE_CSV, index=False)
    plot_feature_importance(importance)
    plot_predicted_vs_actual(regressor, X_test, yr_test)

    print(f"\nSaved {config.MODEL_PATH} (regressor: {best_reg}, classifier: {best_clf})")
    print("Top factors (send these to Person B for the app):")
    print(importance.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
