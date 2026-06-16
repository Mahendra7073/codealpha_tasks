
from __future__ import annotations

from dataclasses import dataclass
from textwrap import dedent

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
class SalesArtifacts:
    cleaned_data: pd.DataFrame
    metrics: pd.DataFrame
    best_model_name: str
    best_model: Pipeline


def load_dataset() -> pd.DataFrame:
    csv_path = detect_csv(RAW_DATA_DIR)
    return normalise_columns(pd.read_csv(csv_path))


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    extra_index_columns = [col for col in df.columns if col.startswith("unnamed")]
    if extra_index_columns:
        df = df.drop(columns=extra_index_columns)

    required_map = {
        "tv": "tv",
        "radio": "radio",
        "newspaper": "newspaper",
        "sales": "sales",
    }
    missing = [value for value in required_map.values() if value not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.drop_duplicates().dropna(subset=["tv", "radio", "newspaper", "sales"])
    for column in ["tv", "radio", "newspaper", "sales"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=["tv", "radio", "newspaper", "sales"]).reset_index(drop=True)
    return df


def create_eda(df: pd.DataFrame) -> None:
    ensure_directories([CHARTS_DIR])
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 6))
    sns.heatmap(df[["tv", "radio", "newspaper", "sales"]].corr(), annot=True, cmap="YlGnBu", fmt=".2f")
    save_figure(CHARTS_DIR / "correlation_heatmap.png", "Advertising Correlation Heatmap")

    for feature in ["tv", "radio", "newspaper"]:
        plt.figure(figsize=(7, 5))
        sns.scatterplot(data=df, x=feature, y="sales", alpha=0.7)
        save_figure(CHARTS_DIR / f"{feature}_vs_sales.png", f"{feature.title()} Spend vs Sales")

    plt.figure(figsize=(9, 5))
    df[["tv", "radio", "newspaper"]].mean().sort_values(ascending=False).plot(kind="bar", color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    save_figure(CHARTS_DIR / "average_spend_trend.png", "Average Advertising Spend by Platform")


def build_models() -> dict[str, Pipeline]:
    numeric_features = ["tv", "radio", "newspaper"]
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_features,
            )
        ]
    )
    return {
        "Linear Regression": Pipeline([("preprocessor", preprocessor), ("model", LinearRegression())]),
        "Random Forest": Pipeline(
            [("preprocessor", preprocessor), ("model", RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE))]
        ),
        "Gradient Boosting": Pipeline(
            [("preprocessor", preprocessor), ("model", GradientBoostingRegressor(random_state=RANDOM_STATE))]
        ),
    }


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mse)),
        "r2_score": r2_score(y_true, y_pred),
    }


def feature_contribution(best_model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    estimator = best_model.named_steps["model"]
    features = X_test.columns.tolist()
    if hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importance = np.abs(estimator.coef_)
    else:
        result = permutation_importance(best_model, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE)
        importance = result.importances_mean
    return pd.DataFrame({"feature": features, "importance": importance}).sort_values("importance", ascending=False)


def train_and_evaluate(df: pd.DataFrame) -> SalesArtifacts:
    X = df[["tv", "radio", "newspaper"]]
    y = df["sales"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    models = build_models()
    results = []
    best_model_name = ""
    best_model = None
    best_rmse = float("inf")
    best_predictions = None

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = evaluate_predictions(y_test, predictions)
        results.append({"model": model_name, **metrics})
        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            best_model_name = model_name
            best_model = model
            best_predictions = predictions

    metrics_df = pd.DataFrame(results).sort_values("rmse", ascending=True)
    contribution_df = feature_contribution(best_model, X_test, y_test)

    plt.figure(figsize=(7, 7))
    sns.scatterplot(x=y_test, y=best_predictions, alpha=0.7)
    min_val = min(y_test.min(), best_predictions.min())
    max_val = max(y_test.max(), best_predictions.max())
    plt.plot([min_val, max_val], [min_val, max_val], color="red", linestyle="--")
    plt.xlabel("Actual Sales")
    plt.ylabel("Predicted Sales")
    save_figure(CHARTS_DIR / "actual_vs_predicted.png", "Actual vs Predicted Sales")

    plt.figure(figsize=(8, 5))
    sns.barplot(data=contribution_df, x="feature", y="importance", hue="feature", palette="Set2", legend=False)
    save_figure(CHARTS_DIR / "feature_importance.png", "Advertising Channel Contribution")

    best_channel = contribution_df.iloc[0]["feature"]

    ensure_directories([PROCESSED_DATA_DIR, REPORTS_DIR, PREDICTIONS_DIR])
    write_csv(PROCESSED_DATA_DIR / "advertising_cleaned.csv", df)
    write_csv(REPORTS_DIR / "model_metrics.csv", metrics_df)
    write_csv(REPORTS_DIR / "feature_importance.csv", contribution_df)
    write_json(
        PREDICTIONS_DIR / "sample_request.json",
        {"tv": 230.1, "radio": 37.8, "newspaper": 69.2},
    )
    dump_joblib(MODEL_PATH, {"model": best_model, "features": ["tv", "radio", "newspaper"]})

    report = dedent(
        f"""
        # Sales Prediction Report

        ## Executive Summary

        The pipeline identified **{best_model_name}** as the strongest model for estimating sales from advertising spend.

        ## Methodology

        - Input features: **TV, Radio, Newspaper**
        - Evaluation metrics: **MAE, RMSE, R2**
        - Highest contribution channel: **{best_channel.title()}**

        ## Results

        {metrics_df.to_markdown(index=False)}

        ## Conclusions

        - Prioritize the highest-contributing channel in incremental budget tests.
        - Use radio and TV as strong primary levers when correlation and model importance align.
        - Treat newspaper spend as a secondary optimization area unless campaign context suggests otherwise.
        """
    )
    write_markdown(REPORTS_DIR / "sales_prediction_report.md", report)

    return SalesArtifacts(cleaned_data=df, metrics=metrics_df, best_model_name=best_model_name, best_model=best_model)


def run_pipeline() -> SalesArtifacts:
    ensure_directories([RAW_DATA_DIR, PROCESSED_DATA_DIR, CHARTS_DIR, REPORTS_DIR, PREDICTIONS_DIR, MODEL_PATH.parent])
    df = clean_dataset(load_dataset())
    create_eda(df)
    return train_and_evaluate(df)
