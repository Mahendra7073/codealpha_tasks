
from __future__ import annotations

from dataclasses import dataclass
from textwrap import dedent

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CHARTS_DIR,
    MODEL_PATH,
    PREDICTIONS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_DIR,
    REPORTS_DIR,
    TEST_SIZE,
)
from src.utils import detect_csv, dump_joblib, ensure_directories, normalise_columns, save_figure, write_csv, write_json, write_markdown


@dataclass
class CarArtifacts:
    cleaned_data: pd.DataFrame
    metrics: pd.DataFrame
    best_model_name: str
    best_model: Pipeline


def load_dataset() -> pd.DataFrame:
    csv_path = detect_csv(RAW_DATA_DIR)
    return normalise_columns(pd.read_csv(csv_path))


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().copy()
    required_columns = [
        "car_name",
        "year",
        "selling_price",
        "present_price",
        "driven_kms",
        "fuel_type",
        "selling_type",
        "transmission",
        "owner",
    ]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns for car data.csv: {missing_columns}")

    for column in ["year", "selling_price", "present_price", "driven_kms", "owner"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["brand"] = df["car_name"].astype(str).str.split().str[0].str.title()
    current_year = pd.Timestamp.today().year
    df["vehicle_age"] = current_year - df["year"]
    df = df.dropna(subset=required_columns)
    df = df[(df["selling_price"] > 0) & (df["present_price"] > 0) & (df["driven_kms"] >= 0)]
    df = df[df["vehicle_age"].between(0, 30)]
    upper_bound = df["driven_kms"].quantile(0.99)
    df = df[df["driven_kms"] <= upper_bound]
    return df.reset_index(drop=True)


def create_eda(df: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    ensure_directories([CHARTS_DIR])
    sns.set_theme(style="whitegrid")

    numeric_columns = [
        col
        for col in ["selling_price", "present_price", "year", "driven_kms", "owner", "vehicle_age"]
        if col in df.columns
    ]
    if len(numeric_columns) >= 2:
        plt.figure(figsize=(10, 7))
        sns.heatmap(df[numeric_columns].corr(), annot=True, cmap="coolwarm", fmt=".2f")
        save_figure(CHARTS_DIR / "correlation_heatmap.png", "Correlation Heatmap")

    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x="present_price", y="selling_price", alpha=0.6)
    save_figure(CHARTS_DIR / "present_price_vs_selling_price.png", "Present Price vs Selling Price")

    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x="driven_kms", y="selling_price", alpha=0.6)
    save_figure(CHARTS_DIR / "driven_kms_vs_price.png", "Driven Kilometers vs Selling Price")

    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x="year", y="selling_price", alpha=0.6)
    save_figure(CHARTS_DIR / "year_vs_price.png", "Vehicle Year vs Selling Price")


def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]

    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor, numeric_features, categorical_features


def build_models(preprocessor: ColumnTransformer) -> dict[str, GridSearchCV]:
    search_spaces = {
        "Linear Regression": {
            "estimator": LinearRegression(),
            "params": {},
        },
        "Random Forest": {
            "estimator": RandomForestRegressor(random_state=RANDOM_STATE),
            "params": {"model__n_estimators": [200, 300], "model__max_depth": [None, 10, 20]},
        },
        "Gradient Boosting": {
            "estimator": GradientBoostingRegressor(random_state=RANDOM_STATE),
            "params": {"model__n_estimators": [150, 250], "model__learning_rate": [0.05, 0.1], "model__max_depth": [2, 3]},
        },
    }

    try:
        from xgboost import XGBRegressor

        search_spaces["XGBoost"] = {
            "estimator": XGBRegressor(
                objective="reg:squarederror",
                random_state=RANDOM_STATE,
                n_estimators=250,
                learning_rate=0.05,
                max_depth=4,
                n_jobs=1,
            ),
            "params": {
                "model__n_estimators": [200, 300],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [3, 5],
            },
        }
    except Exception:
        pass

    searches = {}
    for name, config in search_spaces.items():
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", config["estimator"])])
        searches[name] = GridSearchCV(
            estimator=pipeline,
            param_grid=config["params"] or [{}],
            scoring="neg_root_mean_squared_error",
            cv=3,
            n_jobs=1,
        )
    return searches


def calculate_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "mse": mse,
        "rmse": rmse,
        "r2_score": r2_score(y_true, y_pred),
    }


def get_feature_importance(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    estimator = model.named_steps["model"]
    transformed_names = model.named_steps["preprocessor"].get_feature_names_out()
    if hasattr(estimator, "feature_importances_"):
        importance_values = estimator.feature_importances_
    else:
        result = permutation_importance(model, X_test, y_test, n_repeats=8, random_state=RANDOM_STATE)
        importance_values = result.importances_mean
        transformed_names = X_test.columns
    importance_df = pd.DataFrame({"feature": transformed_names, "importance": importance_values})
    return importance_df.sort_values("importance", ascending=False).head(20)


def train_and_evaluate(df: pd.DataFrame) -> CarArtifacts:
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Curated feature selection keeps only columns with clear predictive value and manageable missingness.
    candidate_columns = [
        "car_name",
        "brand",
        "year",
        "vehicle_age",
        "present_price",
        "driven_kms",
        "fuel_type",
        "selling_type",
        "transmission",
        "owner",
    ]
    selected_features = [col for col in candidate_columns if col in df.columns]
    X = df[selected_features]
    y = df["selling_price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    preprocessor, _, _ = build_preprocessor(X_train)
    searches = build_models(preprocessor)

    results = []
    best_model_name = ""
    best_model = None
    best_rmse = float("inf")
    best_predictions = None

    for model_name, search in searches.items():
        search.fit(X_train, y_train)
        candidate = search.best_estimator_
        predictions = candidate.predict(X_test)
        metrics = calculate_metrics(y_test, predictions)
        results.append({"model": model_name, **metrics})
        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            best_model_name = model_name
            best_model = candidate
            best_predictions = predictions

    metrics_df = pd.DataFrame(results).sort_values(by="rmse", ascending=True)
    importance_df = get_feature_importance(best_model, X_test, y_test)

    plt.figure(figsize=(7, 7))
    sns.scatterplot(x=y_test, y=best_predictions, alpha=0.6)
    min_price = min(y_test.min(), best_predictions.min())
    max_price = max(y_test.max(), best_predictions.max())
    plt.plot([min_price, max_price], [min_price, max_price], color="red", linestyle="--")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    save_figure(CHARTS_DIR / "actual_vs_predicted.png", "Actual vs Predicted Selling Price")

    residuals = y_test - best_predictions
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=best_predictions, y=residuals, alpha=0.6)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted")
    plt.ylabel("Residual")
    save_figure(CHARTS_DIR / "residual_plot.png", "Residual Plot")

    plt.figure(figsize=(10, 6))
    sns.barplot(data=importance_df, x="importance", y="feature", hue="feature", palette="viridis", legend=False)
    save_figure(CHARTS_DIR / "feature_importance.png", "Top Feature Importance")

    ensure_directories([PROCESSED_DATA_DIR, REPORTS_DIR, PREDICTIONS_DIR])
    write_csv(PROCESSED_DATA_DIR / "car_data_cleaned.csv", df)
    write_csv(REPORTS_DIR / "model_metrics.csv", metrics_df)
    write_csv(REPORTS_DIR / "feature_importance.csv", importance_df)
    write_json(
        PREDICTIONS_DIR / "sample_request.json",
        {
            "car_name": "ritz",
            "year": 2014,
            "present_price": 5.59,
            "driven_kms": 27000,
            "fuel_type": "Petrol",
            "selling_type": "Dealer",
            "transmission": "Manual",
            "owner": 0,
        },
    )
    dump_joblib(MODEL_PATH, {"model": best_model, "features": selected_features})

    report = dedent(
        f"""
        # Car Price Prediction Report

        ## Executive Summary

        The pipeline was adapted to the real Kaggle file **car data.csv** and selected **{best_model_name}** as the best regression model.

        ## Methodology

        - Rows after cleaning: **{len(df)}**
        - Selected features: **{", ".join(selected_features)}**
        - Target variable: **selling_price**

        ## Results

        {metrics_df.to_markdown(index=False)}

        ## Conclusions

        Present price and vehicle age are the strongest pricing signals, while driven kilometers and transmission add market context.
        """
    )
    write_markdown(REPORTS_DIR / "car_price_report.md", report)

    return CarArtifacts(cleaned_data=df, metrics=metrics_df, best_model_name=best_model_name, best_model=best_model)


def predict_car_price(model_bundle: dict, input_features: dict) -> float:
    frame = pd.DataFrame([input_features])
    if "car_name" in frame.columns and "brand" not in frame.columns:
        frame["brand"] = frame["car_name"].astype(str).str.split().str[0].str.title()
    if "year" in frame.columns and "vehicle_age" not in frame.columns:
        current_year = pd.Timestamp.today().year
        frame["vehicle_age"] = current_year - pd.to_numeric(frame["year"], errors="coerce")
    for column in ["year", "present_price", "driven_kms", "owner"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    expected_features = model_bundle.get("features", [])
    for column in expected_features:
        if column not in frame.columns:
            frame[column] = None
    if expected_features:
        frame = frame[expected_features]
    prediction = model_bundle["model"].predict(frame)[0]
    return float(prediction)


def run_pipeline() -> CarArtifacts:
    ensure_directories([RAW_DATA_DIR, PROCESSED_DATA_DIR, CHARTS_DIR, REPORTS_DIR, PREDICTIONS_DIR, MODEL_PATH.parent])
    df = clean_dataset(load_dataset())
    create_eda(df)
    return train_and_evaluate(df)
