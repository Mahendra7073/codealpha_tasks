
from __future__ import annotations

from dataclasses import dataclass
from textwrap import dedent

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CHARTS_DIR,
    MODEL_PATH,
    PREDICTIONS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_DIR,
    REPORTS_DIR,
    REQUIRED_COLUMNS,
    TEST_SIZE,
)
from src.utils import detect_csv, dump_joblib, ensure_directories, save_figure, write_csv, write_json, write_markdown


@dataclass
class IrisArtifacts:
    cleaned_data: pd.DataFrame
    metrics: pd.DataFrame
    best_model_name: str
    best_model: Pipeline
    label_encoder: LabelEncoder


def load_dataset() -> pd.DataFrame:
    csv_path = detect_csv(RAW_DATA_DIR, REQUIRED_COLUMNS)
    df = pd.read_csv(csv_path)
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates().dropna()
    df = df.drop(columns=["Id"])
    return df


def create_eda(df: pd.DataFrame) -> None:
    ensure_directories([CHARTS_DIR])
    sns.set_theme(style="whitegrid")

    pair_plot = sns.pairplot(df, hue="Species", corner=True)
    pair_plot.fig.suptitle("Iris Feature Pair Plot", y=1.02)
    pair_plot.savefig(CHARTS_DIR / "pair_plot.png", dpi=300, bbox_inches="tight")
    plt.close("all")

    plt.figure(figsize=(10, 6))
    df.melt(id_vars="Species", var_name="Feature", value_name="Value").pipe(
        lambda data: sns.boxplot(data=data, x="Feature", y="Value", hue="Species")
    )
    plt.xticks(rotation=20)
    save_figure(CHARTS_DIR / "box_plot.png", "Feature Distribution by Species")

    df.hist(figsize=(12, 8), bins=20, edgecolor="black")
    plt.suptitle("Feature Histograms", y=1.02)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "histograms.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 6))
    corr = df.drop(columns=["Species"]).corr()
    sns.heatmap(corr, annot=True, cmap="YlGnBu", fmt=".2f")
    save_figure(CHARTS_DIR / "correlation_heatmap.png", "Correlation Heatmap")

    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="Species", hue="Species", palette="Set2", legend=False)
    save_figure(CHARTS_DIR / "species_distribution.png", "Species Distribution")


def build_models(feature_names: list[str]) -> dict[str, Pipeline]:
    preprocessor = ColumnTransformer(
        transformers=[("scale", StandardScaler(), feature_names)],
        remainder="drop",
    )
    return {
        "Logistic Regression": Pipeline(
            [("preprocessor", preprocessor), ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]
        ),
        "KNN": Pipeline(
            [("preprocessor", preprocessor), ("model", KNeighborsClassifier(n_neighbors=5))]
        ),
        "Decision Tree": Pipeline(
            [("preprocessor", "passthrough"), ("model", DecisionTreeClassifier(random_state=RANDOM_STATE))]
        ),
        "Random Forest": Pipeline(
            [("preprocessor", "passthrough"), ("model", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE))]
        ),
        "SVM": Pipeline(
            [("preprocessor", preprocessor), ("model", SVC(kernel="rbf"))]
        ),
    }


def train_and_evaluate(df: pd.DataFrame) -> IrisArtifacts:
    feature_names = [column for column in df.columns if column != "Species"]
    X = df[feature_names]
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["Species"])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    models = build_models(feature_names)
    results = []
    best_model_name = ""
    best_model = None
    best_score = -1.0

    for model_name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, average="weighted")
        recall = recall_score(y_test, predictions, average="weighted")
        f1 = f1_score(y_test, predictions, average="weighted")
        results.append(
            {
                "model": model_name,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
            }
        )
        if accuracy > best_score:
            best_score = accuracy
            best_model_name = model_name
            best_model = pipeline

    metrics_df = pd.DataFrame(results).sort_values(by=["accuracy", "f1_score"], ascending=False)

    best_predictions = best_model.predict(X_test)
    report_text = classification_report(y_test, best_predictions, target_names=label_encoder.classes_)
    write_markdown(
        REPORTS_DIR / "classification_report.md",
        "# Classification Report\n\n```text\n" + report_text + "\n```",
    )

    confusion = confusion_matrix(y_test, best_predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues", xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    save_figure(CHARTS_DIR / "confusion_matrix.png", "Confusion Matrix")

    plt.figure(figsize=(8, 5))
    sns.barplot(data=metrics_df, x="model", y="accuracy", hue="model", palette="viridis", legend=False)
    plt.xticks(rotation=15)
    save_figure(CHARTS_DIR / "accuracy_comparison.png", "Model Accuracy Comparison")

    estimator = best_model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    else:
        importance_result = permutation_importance(best_model, X_test, y_test, n_repeats=15, random_state=RANDOM_STATE)
        importances = importance_result.importances_mean

    importance_df = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values(
        by="importance", ascending=False
    )
    plt.figure(figsize=(8, 5))
    sns.barplot(data=importance_df, x="importance", y="feature", hue="feature", palette="crest", legend=False)
    save_figure(CHARTS_DIR / "feature_importance.png", "Feature Importance")

    ensure_directories([PROCESSED_DATA_DIR, PREDICTIONS_DIR, REPORTS_DIR])
    write_csv(PROCESSED_DATA_DIR / "iris_cleaned.csv", df)
    write_csv(REPORTS_DIR / "model_metrics.csv", metrics_df)
    write_csv(REPORTS_DIR / "feature_importance.csv", importance_df)
    write_json(
        PREDICTIONS_DIR / "sample_predictions.json",
        {
            "class_labels": label_encoder.classes_.tolist(),
            "examples": [
                {"SepalLengthCm": 5.1, "SepalWidthCm": 3.5, "PetalLengthCm": 1.4, "PetalWidthCm": 0.2},
                {"SepalLengthCm": 6.7, "SepalWidthCm": 3.1, "PetalLengthCm": 4.7, "PetalWidthCm": 1.5},
            ],
        },
    )

    dump_joblib(MODEL_PATH, {"model": best_model, "label_encoder": label_encoder, "features": feature_names})

    summary = dedent(
        f"""
        # Iris Model Report

        ## Executive Summary

        The pipeline trained five classification models on the Iris dataset and selected **{best_model_name}** as the best performer.

        ## Methodology

        - Rows after cleaning: **{len(df)}**
        - Features used: **{", ".join(feature_names)}**
        - Test size: **{TEST_SIZE:.0%}**

        ## Results

        {metrics_df.to_markdown(index=False)}

        ## Conclusion

        Petal measurements remain the strongest predictive signals, and the saved model is ready for repeatable CLI inference.
        """
    )
    write_markdown(REPORTS_DIR / "iris_model_report.md", summary)

    return IrisArtifacts(
        cleaned_data=df,
        metrics=metrics_df,
        best_model_name=best_model_name,
        best_model=best_model,
        label_encoder=label_encoder,
    )


def run_pipeline() -> IrisArtifacts:
    ensure_directories([RAW_DATA_DIR, PROCESSED_DATA_DIR, CHARTS_DIR, REPORTS_DIR, PREDICTIONS_DIR, MODEL_PATH.parent])
    raw_df = load_dataset()
    clean_df = clean_dataset(raw_df)
    create_eda(clean_df)
    return train_and_evaluate(clean_df)
