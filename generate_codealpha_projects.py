from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parent
AUTHOR = "Mahendra Gurjar"


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.rstrip() + "\n", encoding="utf-8")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def make_notebook(title: str, intro: str, code_lines: list[str]) -> dict:
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [f"# {title}\n", "\n", intro.strip() + "\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from pathlib import Path\n",
                    "import sys\n",
                    "\n",
                    "project_root = Path.cwd().resolve().parents[0]\n",
                    "if str(project_root) not in sys.path:\n",
                    "    sys.path.append(str(project_root))\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line if line.endswith("\n") else line + "\n" for line in code_lines],
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


LICENSE_TEXT = dedent(
    f"""
    MIT License

    Copyright (c) 2026 {AUTHOR}

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
    """
)


COMMON_GITIGNORE = dedent(
    """
    __pycache__/
    *.py[cod]
    .Python
    .ipynb_checkpoints/
    .pytest_cache/
    .mypy_cache/
    .DS_Store

    .venv/
    venv/
    env/

    data/raw/*
    !data/raw/.gitkeep
    !data/raw/README.md

    datasets/
    models/*.pkl
    models/*.joblib
    outputs/predictions/*.csv
    outputs/predictions/*.json
    """
)


COMMON_REQUIREMENTS = dedent(
    """
    pandas>=2.2.0
    numpy>=1.26.0
    matplotlib>=3.8.0
    seaborn>=0.13.0
    scikit-learn>=1.5.0
    joblib>=1.4.0
    tabulate>=0.9.0
    xgboost>=2.1.0
    jupyter>=1.0.0
    notebook>=7.2.0
    """
)


def root_readme() -> str:
    return dedent(
        f"""
        # CodeAlpha Data Science Internship Portfolio

        This workspace contains four recruiter-friendly, GitHub-ready projects built for the CodeAlpha Data Science Internship by {AUTHOR}.

        ## Projects

        1. `CodeAlpha_Iris_Flower_Classification`
        2. `CodeAlpha_Unemployment_Analysis`
        3. `CodeAlpha_Car_Price_Prediction`
        4. `CodeAlpha_Sales_Prediction`

        Each project includes:

        - a production-style `src/` package
        - a clean notebook
        - a `main.py` entry point
        - report templates and portfolio assets
        - ready-to-run output directories
        - a project-specific README and requirements file

        ## Dataset Placement

        Download each Kaggle dataset manually and place the CSV file inside the matching project's `data/raw/` directory. The pipelines auto-discover the dataset and run without code changes.

        ## Generate Everything Again

        ```bash
        python generate_codealpha_projects.py
        ```
        """
    )


IRIS_UTILS = dedent(
    """
    from __future__ import annotations

    import json
    from pathlib import Path
    from typing import Iterable

    import matplotlib.pyplot as plt
    import pandas as pd


    def ensure_directories(paths: Iterable[Path]) -> None:
        for path in paths:
            path.mkdir(parents=True, exist_ok=True)


    def detect_csv(data_dir: Path, required_columns: list[str]) -> Path:
        csv_files = sorted(data_dir.rglob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV file found in {data_dir}. Download the dataset and place it inside data/raw/."
            )

        for csv_path in csv_files:
            df = pd.read_csv(csv_path)
            if set(required_columns).issubset(df.columns):
                return csv_path

        searched = "\\n".join(str(path) for path in csv_files)
        raise ValueError(
            "Unable to find a CSV file with the required columns.\\n"
            f"Expected columns: {required_columns}\\nSearched files:\\n{searched}"
        )


    def save_figure(path: Path, title: str | None = None) -> None:
        if title:
            plt.title(title)
        plt.tight_layout()
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()


    def write_markdown(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content.rstrip() + "\\n", encoding="utf-8")


    def write_json(path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    """
)


IRIS_CONFIG = dedent(
    """
    from __future__ import annotations

    from pathlib import Path


    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = PROJECT_ROOT / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    MODELS_DIR = PROJECT_ROOT / "models"
    OUTPUTS_DIR = PROJECT_ROOT / "outputs"
    CHARTS_DIR = OUTPUTS_DIR / "charts"
    REPORTS_DIR = OUTPUTS_DIR / "reports"
    PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"

    REQUIRED_COLUMNS = [
        "Id",
        "SepalLengthCm",
        "SepalWidthCm",
        "PetalLengthCm",
        "PetalWidthCm",
        "Species",
    ]

    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    MODEL_PATH = MODELS_DIR / "best_iris_model.pkl"
    """
)


IRIS_PIPELINE = dedent(
    """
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
    from src.utils import detect_csv, ensure_directories, save_figure, write_json, write_markdown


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
        sns.countplot(data=df, x="Species", palette="Set2")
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
                [("preprocessor", preprocessor), ("model", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE))]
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
            "# Classification Report\\n\\n```text\\n" + report_text + "\\n```",
        )

        confusion = confusion_matrix(y_test, best_predictions)
        plt.figure(figsize=(6, 5))
        sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues", xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        save_figure(CHARTS_DIR / "confusion_matrix.png", "Confusion Matrix")

        plt.figure(figsize=(8, 5))
        sns.barplot(data=metrics_df, x="model", y="accuracy", palette="viridis")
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
        sns.barplot(data=importance_df, x="importance", y="feature", palette="crest")
        save_figure(CHARTS_DIR / "feature_importance.png", "Feature Importance")

        ensure_directories([PROCESSED_DATA_DIR, PREDICTIONS_DIR, REPORTS_DIR])
        df.to_csv(PROCESSED_DATA_DIR / "iris_cleaned.csv", index=False)
        metrics_df.to_csv(REPORTS_DIR / "model_metrics.csv", index=False)
        importance_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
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

        joblib.dump(
            {"model": best_model, "label_encoder": label_encoder, "features": feature_names},
            MODEL_PATH,
        )

        summary = dedent(
            f\"\"\"
            # Iris Model Report

            - Best model: **{best_model_name}**
            - Rows after cleaning: **{len(df)}**
            - Features used: **{", ".join(feature_names)}**

            ## Metrics Snapshot

            {metrics_df.to_markdown(index=False)}
            \"\"\"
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
    """
)


IRIS_MAIN = dedent(
    """
    from __future__ import annotations

    from src.pipeline import run_pipeline


    def main() -> None:
        artifacts = run_pipeline()
        print(f"Best model: {artifacts.best_model_name}")
        print("Saved model: models/best_iris_model.pkl")
        print("Generated outputs inside outputs/.")


    if __name__ == "__main__":
        main()
    """
)


IRIS_PREDICT = dedent(
    """
    from __future__ import annotations

    import argparse

    import joblib
    import pandas as pd

    from src.config import MODEL_PATH


    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Predict iris species from flower measurements.")
        parser.add_argument("--sepal-length", type=float, required=True)
        parser.add_argument("--sepal-width", type=float, required=True)
        parser.add_argument("--petal-length", type=float, required=True)
        parser.add_argument("--petal-width", type=float, required=True)
        return parser


    def main() -> None:
        args = build_parser().parse_args()
        bundle = joblib.load(MODEL_PATH)
        feature_frame = pd.DataFrame(
            [
                {
                    "SepalLengthCm": args.sepal_length,
                    "SepalWidthCm": args.sepal_width,
                    "PetalLengthCm": args.petal_length,
                    "PetalWidthCm": args.petal_width,
                }
            ]
        )
        prediction = bundle["model"].predict(feature_frame)
        species = bundle["label_encoder"].inverse_transform(prediction)[0]
        print(f"Predicted Species: {species}")


    if __name__ == "__main__":
        main()
    """
)


IRIS_DATA_README = dedent(
    """
    Place the Iris CSV downloaded from Kaggle in this folder.

    Expected columns:

    - `Id`
    - `SepalLengthCm`
    - `SepalWidthCm`
    - `PetalLengthCm`
    - `PetalWidthCm`
    - `Species`
    """
)


IRIS_PORTFOLIO = dedent(
    """
    # Portfolio Assets

    ## GitHub Repository Description

    End-to-end Iris flower classification project featuring EDA, model comparison, evaluation reporting, feature importance analysis, and a reusable inference script.

    ## Project Highlights

    - Compared five classification algorithms in a reproducible pipeline.
    - Automated chart generation, reporting, and model serialization.
    - Built recruiter-friendly documentation and notebook support.

    ## Key Learnings

    - Importance of clean feature pipelines and consistent evaluation metrics.
    - How to compare classical ML models on small structured datasets.
    - How to package notebook work into reusable scripts.

    ## Technologies Used

    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Scikit-learn
    - Joblib

    ## Results Summary

    The project trains multiple supervised learning models and selects the strongest performer based on test-set accuracy and F1 score. Outputs include confusion matrices, comparison charts, and a serialized deployment-ready model.

    ## Recruiter-Friendly Description

    Built a production-style machine learning classification project from raw data through model deployment artifacts. The repository demonstrates EDA, feature preparation, model benchmarking, metrics reporting, and CLI-based prediction in a clean engineering structure.

    ## LinkedIn Project Description

    I built an end-to-end Iris Flower Classification project as part of my CodeAlpha Data Science Internship. The project covers data cleaning, exploratory data analysis, feature preparation, model training, evaluation, and deployment-style model saving. I compared Logistic Regression, KNN, Decision Tree, Random Forest, and SVM, then selected the best-performing model based on accuracy and F1 score. To make the repository portfolio-ready, I organized the code into reusable modules, added automated reporting, generated professional visualizations, and created a CLI prediction script. This project helped me strengthen both my machine learning fundamentals and software engineering practices, especially around reproducible workflows, modular project structure, and GitHub-ready documentation. It is a compact but strong demonstration of how I turn a simple dataset into a clean, recruiter-friendly machine learning repository.

    ## Resume Bullet Points

    - Built an end-to-end Iris classification pipeline with automated cleaning, EDA, model comparison, and persistence.
    - Benchmarked Logistic Regression, KNN, Decision Tree, Random Forest, and SVM using weighted classification metrics.
    - Generated reusable visual outputs including pair plots, confusion matrices, heatmaps, and feature importance charts.
    - Structured the project with modular Python packages, notebook support, and CLI-based inference for portfolio readiness.
    - Delivered recruiter-friendly documentation with installation steps, workflow notes, and summarized business-style insights.

    ## GitHub Topics

    - data-science
    - machine-learning
    - iris-classification
    - scikit-learn
    - exploratory-data-analysis
    - python-project
    - classification-models
    - ml-pipeline
    - portfolio-project
    - codealpha
    """
)


IRIS_README = dedent(
    f"""
    # Iris Flower Classification

    ![Project Banner](https://img.shields.io/badge/CodeAlpha-Iris%20Flower%20Classification-0a7ea4?style=for-the-badge)

    ## Introduction

    This project builds a complete machine learning workflow for classifying Iris flowers into species using sepal and petal measurements. It is designed as a recruiter-friendly GitHub repository with clean code, modular structure, visual storytelling, and production-style artifacts.

    ## Problem Statement

    Predict the species of an Iris flower from structured botanical measurements while comparing multiple classification models and selecting the best-performing approach.

    ## Dataset Description

    Source: Kaggle Iris CSV dataset.

    Expected columns:

    - `Id`
    - `SepalLengthCm`
    - `SepalWidthCm`
    - `PetalLengthCm`
    - `PetalWidthCm`
    - `Species`

    ## Workflow

    1. Load and validate the dataset
    2. Clean missing values and duplicates
    3. Drop the unnecessary `Id` column
    4. Perform EDA and generate charts
    5. Encode the target labels
    6. Train multiple classification models
    7. Compare metrics and save the best model
    8. Export reports, charts, and example predictions

    ## EDA Findings

    - Petal features usually provide the strongest class separation.
    - Species classes can be visually inspected using pair plots and box plots.
    - Correlation heatmaps help explain model behavior and feature relevance.

    ## Model Performance

    The pipeline compares:

    - Logistic Regression
    - KNN
    - Decision Tree
    - Random Forest
    - SVM

    The winning model is saved as `models/best_iris_model.pkl`.

    ## Screenshots Section

    After running the project, add generated images from:

    - `outputs/charts/pair_plot.png`
    - `outputs/charts/confusion_matrix.png`
    - `outputs/charts/accuracy_comparison.png`
    - `outputs/charts/feature_importance.png`

    ## Results

    The repository produces classification metrics, confusion matrices, accuracy comparisons, and a reusable prediction script for future inference.

    ## Future Improvements

    - Add experiment tracking with MLflow
    - Introduce cross-validation reporting
    - Package the inference pipeline as a lightweight API

    ## Installation

    ```bash
    pip install -r requirements.txt
    ```

    ## Usage

    Place the Kaggle CSV inside `data/raw/`, then run:

    ```bash
    python main.py
    python predict_iris.py --sepal-length 5.1 --sepal-width 3.5 --petal-length 1.4 --petal-width 0.2
    ```

    ## Author

    {AUTHOR}
    """
)


UNEMPLOYMENT_UTILS = dedent(
    """
    from __future__ import annotations

    import json
    import re
    from pathlib import Path
    from typing import Iterable

    import matplotlib.pyplot as plt
    import pandas as pd


    def ensure_directories(paths: Iterable[Path]) -> None:
        for path in paths:
            path.mkdir(parents=True, exist_ok=True)


    def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = [
            re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", col.strip().lower())).strip("_")
            for col in df.columns
        ]
        return df


    def detect_csv(data_dir: Path) -> Path:
        csv_files = sorted(data_dir.rglob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV file found in {data_dir}. Download the unemployment dataset and place it inside data/raw/."
            )
        preferred = []
        for csv_path in csv_files:
            name = csv_path.name.lower()
            if "unemployment" in name:
                preferred.append(csv_path)
        return preferred[0] if preferred else csv_files[0]


    def save_figure(path: Path, title: str | None = None) -> None:
        if title:
            plt.title(title)
        plt.tight_layout()
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()


    def write_markdown(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content.rstrip() + "\\n", encoding="utf-8")


    def write_json(path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    """
)


UNEMPLOYMENT_CONFIG = dedent(
    """
    from __future__ import annotations

    from pathlib import Path


    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = PROJECT_ROOT / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    MODELS_DIR = PROJECT_ROOT / "models"
    OUTPUTS_DIR = PROJECT_ROOT / "outputs"
    CHARTS_DIR = OUTPUTS_DIR / "charts"
    REPORTS_DIR = OUTPUTS_DIR / "reports"
    PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
    MODEL_PATH = MODELS_DIR / "unemployment_trend_forecaster.pkl"
    RANDOM_STATE = 42
    """
)


UNEMPLOYMENT_PIPELINE = dedent(
    """
    from __future__ import annotations

    from dataclasses import dataclass

    import joblib
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.linear_model import LinearRegression

    from src.config import CHARTS_DIR, MODEL_PATH, PREDICTIONS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR
    from src.utils import detect_csv, ensure_directories, normalise_columns, save_figure, write_json, write_markdown


    @dataclass
    class AnalysisArtifacts:
        cleaned_data: pd.DataFrame
        summary: dict


    def load_dataset() -> pd.DataFrame:
        csv_path = detect_csv(RAW_DATA_DIR)
        df = pd.read_csv(csv_path)
        return normalise_columns(df)


    def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
        rename_map = {
            "estimated_unemployment_rate": "estimated_unemployment_rate_pct",
            "estimated_unemployment_rate_": "estimated_unemployment_rate_pct",
            "estimated_unemployment_rate_%": "estimated_unemployment_rate_pct",
            "estimated_labour_participation_rate": "estimated_labour_participation_rate_pct",
            "estimated_labour_participation_rate_": "estimated_labour_participation_rate_pct",
            "estimated_labour_participation_rate_%": "estimated_labour_participation_rate_pct",
        }
        df = df.rename(columns=rename_map)
        df = df.drop_duplicates().copy()

        for text_col in ["region", "state", "area", "frequency"]:
            if text_col in df.columns:
                df[text_col] = df[text_col].astype(str).str.strip()

        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")

        numeric_columns = [
            "estimated_unemployment_rate_pct",
            "estimated_employed",
            "estimated_labour_participation_rate_pct",
            "longitude",
            "latitude",
        ]
        for column in numeric_columns:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        if "state" not in df.columns and "region" in df.columns:
            df["state"] = df["region"]
        if "region_group" not in df.columns:
            if "area" in df.columns:
                df["region_group"] = df["area"]
            elif "region" in df.columns:
                df["region_group"] = df["region"]

        df = df.dropna(subset=[col for col in ["date", "estimated_unemployment_rate_pct"] if col in df.columns])
        df = df.sort_values("date").reset_index(drop=True)
        df["year_month"] = df["date"].dt.to_period("M").dt.to_timestamp()
        df["month_name"] = df["date"].dt.month_name()
        df["covid_period"] = np.where(df["date"] >= pd.Timestamp("2020-03-01"), "During/After Covid", "Pre-Covid")
        return df


    def create_visuals(df: pd.DataFrame) -> None:
        ensure_directories([CHARTS_DIR])
        sns.set_theme(style="whitegrid")

        monthly_trend = df.groupby("year_month", as_index=False)["estimated_unemployment_rate_pct"].mean()
        plt.figure(figsize=(12, 5))
        sns.lineplot(data=monthly_trend, x="year_month", y="estimated_unemployment_rate_pct", marker="o")
        plt.xticks(rotation=30)
        save_figure(CHARTS_DIR / "monthly_unemployment_trend.png", "Monthly Unemployment Trend")

        if "state" in df.columns:
            top_states = (
                df.groupby("state", as_index=False)["estimated_unemployment_rate_pct"]
                .mean()
                .sort_values("estimated_unemployment_rate_pct", ascending=False)
                .head(10)
            )
            bottom_states = (
                df.groupby("state", as_index=False)["estimated_unemployment_rate_pct"]
                .mean()
                .sort_values("estimated_unemployment_rate_pct", ascending=True)
                .head(10)
            )

            plt.figure(figsize=(11, 6))
            sns.barplot(data=top_states, x="estimated_unemployment_rate_pct", y="state", palette="Reds_r")
            save_figure(CHARTS_DIR / "top_10_states.png", "Top 10 States by Average Unemployment")

            plt.figure(figsize=(11, 6))
            sns.barplot(data=bottom_states, x="estimated_unemployment_rate_pct", y="state", palette="Greens")
            save_figure(CHARTS_DIR / "bottom_10_states.png", "Bottom 10 States by Average Unemployment")

            state_pivot = df.pivot_table(
                index="state",
                columns=df["date"].dt.strftime("%Y-%m"),
                values="estimated_unemployment_rate_pct",
                aggfunc="mean",
            )
            plt.figure(figsize=(14, 10))
            sns.heatmap(state_pivot, cmap="YlOrRd")
            save_figure(CHARTS_DIR / "state_heatmap.png", "State-wise Unemployment Heatmap")

        if "region_group" in df.columns:
            region_summary = (
                df.groupby("region_group", as_index=False)["estimated_unemployment_rate_pct"]
                .mean()
                .sort_values("estimated_unemployment_rate_pct", ascending=False)
            )
            plt.figure(figsize=(10, 6))
            sns.barplot(data=region_summary, x="estimated_unemployment_rate_pct", y="region_group", palette="magma")
            save_figure(CHARTS_DIR / "region_wise_analysis.png", "Region-wise Average Unemployment")

        covid_summary = (
            df.groupby("covid_period", as_index=False)["estimated_unemployment_rate_pct"]
            .mean()
            .sort_values("estimated_unemployment_rate_pct", ascending=False)
        )
        plt.figure(figsize=(8, 5))
        sns.barplot(data=covid_summary, x="covid_period", y="estimated_unemployment_rate_pct", palette="Set2")
        save_figure(CHARTS_DIR / "covid_impact_analysis.png", "Covid Impact Analysis")

        corr_cols = [
            col
            for col in [
                "estimated_unemployment_rate_pct",
                "estimated_employed",
                "estimated_labour_participation_rate_pct",
                "longitude",
                "latitude",
            ]
            if col in df.columns
        ]
        if len(corr_cols) >= 2:
            plt.figure(figsize=(8, 6))
            sns.heatmap(df[corr_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
            save_figure(CHARTS_DIR / "correlation_matrix.png", "Correlation Matrix")

        plt.figure(figsize=(9, 5))
        sns.histplot(df["estimated_unemployment_rate_pct"], kde=True, bins=25, color="#d95f02")
        save_figure(CHARTS_DIR / "distribution_plot.png", "Unemployment Rate Distribution")

        seasonal = (
            df.groupby("month_name", as_index=False)["estimated_unemployment_rate_pct"]
            .mean()
        )
        seasonal["month_order"] = pd.to_datetime(seasonal["month_name"], format="%B").dt.month
        seasonal = seasonal.sort_values("month_order")
        plt.figure(figsize=(12, 5))
        sns.lineplot(data=seasonal, x="month_name", y="estimated_unemployment_rate_pct", marker="o")
        plt.xticks(rotation=30)
        save_figure(CHARTS_DIR / "seasonal_trends.png", "Seasonal Trends in Unemployment")


    def build_forecaster(df: pd.DataFrame) -> dict | None:
        if "state" not in df.columns:
            return None
        work_df = df.groupby(["state", "year_month"], as_index=False)["estimated_unemployment_rate_pct"].mean()
        work_df["month_index"] = (
            work_df["year_month"].dt.year * 12 + work_df["year_month"].dt.month
        )
        state_models = {}
        for state, group in work_df.groupby("state"):
            if len(group) < 3:
                continue
            model = LinearRegression()
            model.fit(group[["month_index"]], group["estimated_unemployment_rate_pct"])
            state_models[state] = model

        if not state_models:
            return None

        bundle = {
            "state_models": state_models,
            "reference_columns": ["month_index"],
            "latest_month_index": int(work_df["month_index"].max()),
        }
        joblib.dump(bundle, MODEL_PATH)
        return bundle


    def generate_report(df: pd.DataFrame) -> dict:
        average_rate = float(df["estimated_unemployment_rate_pct"].mean())
        peak_row = df.loc[df["estimated_unemployment_rate_pct"].idxmax()]
        trough_row = df.loc[df["estimated_unemployment_rate_pct"].idxmin()]
        covid_summary = df.groupby("covid_period")["estimated_unemployment_rate_pct"].mean().to_dict()

        insights = {
            "average_unemployment_rate": round(average_rate, 2),
            "peak_state": peak_row.get("state", "N/A"),
            "peak_rate": round(float(peak_row["estimated_unemployment_rate_pct"]), 2),
            "lowest_state": trough_row.get("state", "N/A"),
            "lowest_rate": round(float(trough_row["estimated_unemployment_rate_pct"]), 2),
            "covid_summary": {k: round(float(v), 2) for k, v in covid_summary.items()},
        }

        top_states_table = ""
        if "state" in df.columns:
            top_states = (
                df.groupby("state", as_index=False)["estimated_unemployment_rate_pct"]
                .mean()
                .sort_values("estimated_unemployment_rate_pct", ascending=False)
                .head(10)
            )
            top_states_table = top_states.to_markdown(index=False)

        report = f\"\"\"# Unemployment Analysis Report

    ## Executive Summary

    This project analyzes unemployment patterns across Indian states and regions, highlights the Covid-era labor shock, and packages the analysis into reusable charts and business-style insights.

    ## Insights

    - Average unemployment rate across the dataset: **{insights['average_unemployment_rate']}%**
    - Highest observed unemployment entry: **{insights['peak_state']}** at **{insights['peak_rate']}%**
    - Lowest observed unemployment entry: **{insights['lowest_state']}** at **{insights['lowest_rate']}%**
    - Covid period comparison: **{insights['covid_summary']}**

    ## Top 10 States

    {top_states_table or "State column unavailable in the detected dataset."}

    ## Economic Observations

    - Labor stress tends to intensify sharply during disruption periods.
    - Regional inequality can be observed through uneven average unemployment rates.
    - Employment and labor participation metrics should be monitored together for better interpretation.

    ## Policy Suggestions

    - Prioritize targeted support in states with consistently high unemployment.
    - Strengthen urban and rural job recovery programs after macroeconomic shocks.
    - Improve labor-market monitoring through higher-frequency state-level reporting.

    ## Conclusions

    The analysis provides a reusable, portfolio-ready workflow for unemployment trend monitoring, policy interpretation, and presentation of economic findings.
    \"\"\"
        write_markdown(REPORTS_DIR / "unemployment_report.md", report)
        return insights


    def run_pipeline() -> AnalysisArtifacts:
        ensure_directories([RAW_DATA_DIR, PROCESSED_DATA_DIR, CHARTS_DIR, REPORTS_DIR, PREDICTIONS_DIR, MODEL_PATH.parent])
        df = clean_dataset(load_dataset())
        df.to_csv(PROCESSED_DATA_DIR / "unemployment_cleaned.csv", index=False)
        create_visuals(df)
        summary = generate_report(df)
        write_json(PREDICTIONS_DIR / "analysis_summary.json", summary)
        build_forecaster(df)
        return AnalysisArtifacts(cleaned_data=df, summary=summary)
    """
)


UNEMPLOYMENT_MAIN = dedent(
    """
    from __future__ import annotations

    from src.pipeline import run_pipeline


    def main() -> None:
        artifacts = run_pipeline()
        print("Unemployment analysis completed.")
        print(f"Processed rows: {len(artifacts.cleaned_data)}")
        print("Report saved to outputs/reports/unemployment_report.md")


    if __name__ == "__main__":
        main()
    """
)


UNEMPLOYMENT_PREDICT = dedent(
    """
    from __future__ import annotations

    import argparse

    import joblib
    import pandas as pd

    from src.config import MODEL_PATH


    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Project a simple unemployment trend for a selected state.")
        parser.add_argument("--state", required=True, help="State name as present in the dataset.")
        parser.add_argument("--months-ahead", type=int, default=1, help="Number of months after the latest training month.")
        return parser


    def main() -> None:
        args = build_parser().parse_args()
        bundle = joblib.load(MODEL_PATH)
        state_models = bundle["state_models"]
        if args.state not in state_models:
            available = ", ".join(sorted(state_models.keys())[:10])
            raise ValueError(f"State not found in the trend forecaster. Example available states: {available}")
        future_index = bundle["latest_month_index"] + args.months_ahead
        frame = pd.DataFrame([{"month_index": future_index}])
        prediction = state_models[args.state].predict(frame)[0]
        print(f"Projected unemployment rate for {args.state}: {prediction:.2f}%")


    if __name__ == "__main__":
        main()
    """
)


UNEMPLOYMENT_DATA_README = dedent(
    """
    Place the unemployment CSV downloaded from Kaggle in this folder.

    Common columns in this dataset family include:

    - `Region`
    - `Date`
    - `Frequency`
    - `Estimated Unemployment Rate (%)`
    - `Estimated Employed`
    - `Estimated Labour Participation Rate (%)`
    - `Area`
    """
)


UNEMPLOYMENT_PORTFOLIO = dedent(
    """
    # Portfolio Assets

    ## GitHub Repository Description

    Portfolio-ready unemployment analysis project with India-focused trend analysis, Covid impact storytelling, state and region dashboards, and automated report generation.

    ## Project Highlights

    - Built a complete analytical workflow from messy CSV ingestion to markdown reporting.
    - Visualized unemployment patterns across time, geography, and Covid periods.
    - Added an optional trend-forecasting utility for future state-level projections.

    ## Key Learnings

    - Cleaning public economic datasets requires strong date parsing and column normalization.
    - Context-rich charts make policy-oriented insights more persuasive.
    - Analytical projects benefit from the same modular engineering standards as ML projects.

    ## Technologies Used

    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Scikit-learn

    ## Results Summary

    The project produces monthly trend charts, state and region analyses, Covid comparison visuals, and a markdown summary report with executive-style findings and recommendations.

    ## Recruiter-Friendly Description

    Developed a full-scale data analysis repository focused on unemployment trends in India. The project demonstrates data cleaning, temporal analysis, geospatial-style segmentation by region and state, automated reporting, and business communication of public-policy insights.

    ## LinkedIn Project Description

    I created an end-to-end Unemployment Analysis project using Python as part of my CodeAlpha Data Science Internship. The goal was to study unemployment trends in India through data cleaning, time-based analysis, regional comparisons, state-wise ranking, Covid impact analysis, and insight generation. I built a modular analysis pipeline that automatically handles formatting, date processing, chart generation, and markdown reporting. To make the project stand out on GitHub, I organized it like a real analytics repository with reusable code, structured outputs, and business-style conclusions rather than only a notebook. I also added an optional forecasting utility for simple state-level trend projections. This project strengthened my skills in exploratory analysis, economic storytelling, visualization, and transforming raw public datasets into polished analytical assets that are easy for recruiters, hiring managers, and collaborators to review.

    ## Resume Bullet Points

    - Built an unemployment analytics pipeline with automated data cleaning, date handling, and regional trend generation.
    - Designed state-wise, region-wise, seasonal, and Covid-impact visualizations for economic interpretation.
    - Authored a reusable markdown report summarizing executive insights, conclusions, and policy suggestions.
    - Structured the repository with modular Python code, portfolio assets, and reproducible analysis outputs.
    - Extended the project with an optional state-level baseline forecaster for future unemployment trend projections.

    ## GitHub Topics

    - unemployment-analysis
    - india-data
    - exploratory-data-analysis
    - economic-analysis
    - data-visualization
    - python-project
    - public-policy
    - time-series-analysis
    - analytics-portfolio
    - codealpha
    """
)


UNEMPLOYMENT_README = dedent(
    f"""
    # Unemployment Analysis with Python

    ![Project Banner](https://img.shields.io/badge/CodeAlpha-Unemployment%20Analysis-c65b2f?style=for-the-badge)

    ## Introduction

    This repository explores unemployment dynamics in India with a strong focus on temporal trends, geography, and Covid-era labor market shifts. It is built as a professional analysis project with modular code, documented outputs, and report-ready visuals.

    ## Problem Statement

    Analyze unemployment patterns across states and regions, quantify Covid-related shifts, and communicate data-driven business and policy insights in a polished format.

    ## Dataset Description

    Source: Kaggle Unemployment in India dataset.

    Expected fields typically include:

    - `Region`
    - `Date`
    - `Frequency`
    - `Estimated Unemployment Rate (%)`
    - `Estimated Employed`
    - `Estimated Labour Participation Rate (%)`
    - `Area`

    ## Workflow

    1. Load and normalize the raw dataset
    2. Clean formatting, dates, and missing values
    3. Generate monthly, state-wise, and region-wise charts
    4. Compare pre-Covid and Covid-era unemployment patterns
    5. Produce a markdown report with key findings and suggestions
    6. Optionally train a baseline trend forecaster for reuse

    ## EDA Findings

    - Monthly trends surface macro-level labor changes quickly.
    - State-wise averages reveal substantial regional imbalance.
    - Covid-era segmentation helps explain abrupt unemployment spikes.

    ## Model Performance

    This project is analysis-first. A lightweight optional baseline forecaster can be generated and stored as `models/unemployment_trend_forecaster.pkl`.

    ## Screenshots Section

    After execution, add generated charts from:

    - `outputs/charts/monthly_unemployment_trend.png`
    - `outputs/charts/top_10_states.png`
    - `outputs/charts/covid_impact_analysis.png`
    - `outputs/charts/correlation_matrix.png`

    ## Results

    The project delivers clean analytical outputs, executive-style findings, and a reusable pipeline for unemployment reporting.

    ## Future Improvements

    - Add richer geospatial visualization layers
    - Introduce formal time-series forecasting models
    - Integrate dashboard deployment for stakeholder use

    ## Installation

    ```bash
    pip install -r requirements.txt
    ```

    ## Usage

    Place the Kaggle CSV inside `data/raw/`, then run:

    ```bash
    python main.py
    python predict_unemployment_rate.py --state Maharashtra --months-ahead 2
    ```

    ## Author

    {AUTHOR}
    """
)


CAR_UTILS = dedent(
    """
    from __future__ import annotations

    import json
    import re
    from pathlib import Path
    from typing import Iterable

    import matplotlib.pyplot as plt
    import pandas as pd


    def ensure_directories(paths: Iterable[Path]) -> None:
        for path in paths:
            path.mkdir(parents=True, exist_ok=True)


    def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = [
            re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", col.strip().lower())).strip("_")
            for col in df.columns
        ]
        return df


    def detect_csv(data_dir: Path) -> Path:
        csv_files = sorted(data_dir.rglob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV file found in {data_dir}. Download the used-car dataset and place it inside data/raw/."
            )
        preferred = []
        for csv_path in csv_files:
            name = csv_path.name.lower()
            if "car" in name or "used" in name:
                preferred.append(csv_path)
        return preferred[0] if preferred else csv_files[0]


    def extract_first_number(value: object) -> float | None:
        if pd.isna(value):
            return None
        match = re.search(r"-?\\d+(?:\\.\\d+)?", str(value).replace(",", ""))
        return float(match.group()) if match else None


    def save_figure(path: Path, title: str | None = None) -> None:
        if title:
            plt.title(title)
        plt.tight_layout()
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()


    def write_markdown(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content.rstrip() + "\\n", encoding="utf-8")


    def write_json(path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    """
)


CAR_CONFIG = dedent(
    """
    from __future__ import annotations

    from pathlib import Path


    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = PROJECT_ROOT / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    MODELS_DIR = PROJECT_ROOT / "models"
    OUTPUTS_DIR = PROJECT_ROOT / "outputs"
    CHARTS_DIR = OUTPUTS_DIR / "charts"
    REPORTS_DIR = OUTPUTS_DIR / "reports"
    PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
    MODEL_PATH = MODELS_DIR / "car_price_model.pkl"
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    """
)


CAR_PIPELINE = dedent(
    """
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
    from src.utils import detect_csv, ensure_directories, extract_first_number, normalise_columns, save_figure, write_json, write_markdown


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

        numeric_text_columns = ["mileage", "engine", "max_power", "torque", "km_driven", "selling_price", "seats", "year"]
        for column in numeric_text_columns:
            if column in df.columns:
                df[column] = df[column].apply(extract_first_number)

        if "name" in df.columns:
            df["brand"] = df["name"].astype(str).str.split().str[0]
        if "year" in df.columns:
            df["vehicle_age"] = 2026 - df["year"]

        if "selling_price" not in df.columns:
            raise ValueError("Expected a 'selling_price' column in the dataset.")

        df = df.dropna(subset=["selling_price"])
        df = df[df["selling_price"] > 0]

        if "km_driven" in df.columns:
            upper_bound = df["km_driven"].quantile(0.99)
            df = df[df["km_driven"].fillna(0) <= upper_bound]

        if "max_power" in df.columns:
            df = df[df["max_power"].fillna(0) >= 0]

        return df.reset_index(drop=True)


    def create_eda(df: pd.DataFrame) -> None:
        ensure_directories([CHARTS_DIR])
        sns.set_theme(style="whitegrid")

        numeric_columns = [col for col in ["selling_price", "year", "km_driven", "mileage", "engine", "max_power", "seats", "vehicle_age"] if col in df.columns]
        if len(numeric_columns) >= 2:
            plt.figure(figsize=(10, 7))
            sns.heatmap(df[numeric_columns].corr(), annot=True, cmap="coolwarm", fmt=".2f")
            save_figure(CHARTS_DIR / "correlation_heatmap.png", "Correlation Heatmap")

        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df, x="km_driven", y="selling_price", alpha=0.6)
        save_figure(CHARTS_DIR / "km_vs_price.png", "Kilometers Driven vs Price")

        if "year" in df.columns:
            plt.figure(figsize=(8, 6))
            sns.scatterplot(data=df, x="year", y="selling_price", alpha=0.6)
            save_figure(CHARTS_DIR / "year_vs_price.png", "Vehicle Year vs Price")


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
                n_jobs=-1,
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
        # Curated feature selection keeps only columns with clear predictive value and manageable missingness.
        candidate_columns = [
            "name",
            "brand",
            "year",
            "vehicle_age",
            "km_driven",
            "fuel",
            "seller_type",
            "transmission",
            "owner",
            "mileage",
            "engine",
            "max_power",
            "torque",
            "seats",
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
        sns.barplot(data=importance_df, x="importance", y="feature", palette="viridis")
        save_figure(CHARTS_DIR / "feature_importance.png", "Top Feature Importance")

        ensure_directories([PROCESSED_DATA_DIR, REPORTS_DIR, PREDICTIONS_DIR])
        df.to_csv(PROCESSED_DATA_DIR / "used_cars_cleaned.csv", index=False)
        metrics_df.to_csv(REPORTS_DIR / "model_metrics.csv", index=False)
        importance_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
        write_json(
            PREDICTIONS_DIR / "sample_request.json",
            {
                "name": "Maruti Swift Dzire VDI",
                "year": 2018,
                "km_driven": 45000,
                "fuel": "Diesel",
                "seller_type": "Individual",
                "transmission": "Manual",
                "owner": "First Owner",
                "mileage": 28.4,
                "engine": 1248,
                "max_power": 74,
                "seats": 5,
            },
        )
        joblib.dump({"model": best_model, "features": selected_features}, MODEL_PATH)

        report = dedent(
            f\"\"\"
            # Car Price Prediction Report

            - Best model: **{best_model_name}**
            - Rows after cleaning: **{len(df)}**
            - Selected features: **{", ".join(selected_features)}**

            ## Evaluation Summary

            {metrics_df.to_markdown(index=False)}
            \"\"\"
        )
        write_markdown(REPORTS_DIR / "car_price_report.md", report)

        return CarArtifacts(cleaned_data=df, metrics=metrics_df, best_model_name=best_model_name, best_model=best_model)


    def predict_car_price(model_bundle: dict, input_features: dict) -> float:
        frame = pd.DataFrame([input_features])
        if "name" in frame.columns and "brand" not in frame.columns:
            frame["brand"] = frame["name"].astype(str).str.split().str[0]
        if "year" in frame.columns and "vehicle_age" not in frame.columns:
            frame["vehicle_age"] = 2026 - pd.to_numeric(frame["year"], errors="coerce")
        for column in ["mileage", "engine", "max_power", "torque", "km_driven", "seats", "year"]:
            if column in frame.columns:
                frame[column] = frame[column].apply(extract_first_number)
        prediction = model_bundle["model"].predict(frame)[0]
        return float(prediction)


    def run_pipeline() -> CarArtifacts:
        ensure_directories([RAW_DATA_DIR, PROCESSED_DATA_DIR, CHARTS_DIR, REPORTS_DIR, PREDICTIONS_DIR, MODEL_PATH.parent])
        df = clean_dataset(load_dataset())
        create_eda(df)
        return train_and_evaluate(df)
    """
)


CAR_MAIN = dedent(
    """
    from __future__ import annotations

    from src.pipeline import run_pipeline


    def main() -> None:
        artifacts = run_pipeline()
        print(f"Best model: {artifacts.best_model_name}")
        print("Saved model: models/car_price_model.pkl")
        print("Reports and charts saved under outputs/.")


    if __name__ == "__main__":
        main()
    """
)


CAR_PREDICT = dedent(
    """
    from __future__ import annotations

    import argparse
    import json

    import joblib

    from src.config import MODEL_PATH
    from src.pipeline import predict_car_price


    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Predict used car selling price.")
        parser.add_argument("--name", required=True)
        parser.add_argument("--year", type=int, required=True)
        parser.add_argument("--km-driven", type=float, required=True)
        parser.add_argument("--fuel", required=True)
        parser.add_argument("--seller-type", required=True)
        parser.add_argument("--transmission", required=True)
        parser.add_argument("--owner", required=True)
        parser.add_argument("--mileage", type=float, required=True)
        parser.add_argument("--engine", type=float, required=True)
        parser.add_argument("--max-power", type=float, required=True)
        parser.add_argument("--seats", type=float, default=5)
        return parser


    def main() -> None:
        args = build_parser().parse_args()
        bundle = joblib.load(MODEL_PATH)
        request_payload = {
            "name": args.name,
            "year": args.year,
            "km_driven": args.km_driven,
            "fuel": args.fuel,
            "seller_type": args.seller_type,
            "transmission": args.transmission,
            "owner": args.owner,
            "mileage": args.mileage,
            "engine": args.engine,
            "max_power": args.max_power,
            "seats": args.seats,
        }
        prediction = predict_car_price(bundle, request_payload)
        print(json.dumps({"predicted_selling_price": round(prediction, 2)}, indent=2))


    if __name__ == "__main__":
        main()
    """
)


CAR_DATA_README = dedent(
    """
    Place the used car price dataset CSV downloaded from Kaggle in this folder.

    Common columns in this dataset family include:

    - `name`
    - `year`
    - `selling_price`
    - `km_driven`
    - `fuel`
    - `seller_type`
    - `transmission`
    - `owner`
    - `mileage`
    - `engine`
    - `max_power`
    - `torque`
    - `seats`
    """
)


CAR_PORTFOLIO = dedent(
    """
    # Portfolio Assets

    ## GitHub Repository Description

    Used car price prediction project with advanced preprocessing, feature engineering, model tuning, residual analysis, and deployment-ready price inference.

    ## Project Highlights

    - Built a regression workflow with preprocessing, model comparison, and hyperparameter tuning.
    - Engineered numerical features from messy automotive text fields.
    - Added a reusable `predict_car_price()` utility and CLI inference script.

    ## Key Learnings

    - Real-world datasets often require aggressive schema normalization and text-to-numeric conversion.
    - Residual analysis is essential for understanding model bias and variance.
    - Regression repositories become more valuable when inference utilities are production oriented.

    ## Technologies Used

    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Scikit-learn
    - XGBoost
    - Joblib

    ## Results Summary

    The pipeline compares Linear Regression, Random Forest, Gradient Boosting, and XGBoost, then selects the best model based on RMSE and R². Outputs include feature importance rankings, residual diagnostics, and a saved estimator for future predictions.

    ## Recruiter-Friendly Description

    Designed a structured machine learning regression repository that translates raw used-car marketplace data into a deployable pricing model. The project demonstrates data cleaning, feature engineering, model tuning, evaluation, and inference packaging in a clean software engineering layout.

    ## LinkedIn Project Description

    I built a complete Car Price Prediction project using machine learning as part of my CodeAlpha Data Science Internship. The project focuses on turning messy used-car listing data into a professional regression pipeline. I handled duplicate removal, missing values, outlier treatment, and feature engineering from text-based attributes such as mileage, engine capacity, power, and ownership details. I compared Linear Regression, Random Forest, Gradient Boosting, and XGBoost, used GridSearchCV for tuning, and evaluated each model using MAE, MSE, RMSE, and R² score. I also generated business-friendly visualizations such as actual vs predicted plots, residual charts, and feature importance analysis. To make the repository portfolio-ready, I included a modular codebase, clean notebook, automated reports, and a reusable `predict_car_price()` utility for future inference.

    ## Resume Bullet Points

    - Built a full regression pipeline for used-car valuation with cleaning, feature engineering, and hyperparameter tuning.
    - Parsed automotive text fields into machine-learning-ready numeric features including mileage, engine, torque, and power.
    - Benchmarked Linear Regression, Random Forest, Gradient Boosting, and XGBoost using MAE, MSE, RMSE, and R².
    - Created residual diagnostics, correlation analysis, and feature importance reporting to explain model behavior.
    - Packaged the best estimator with a reusable prediction function and CLI script for deployment-style inference.

    ## GitHub Topics

    - regression-model
    - car-price-prediction
    - used-cars
    - xgboost
    - feature-engineering
    - scikit-learn
    - predictive-analytics
    - machine-learning
    - portfolio-project
    - codealpha
    """
)


CAR_README = dedent(
    f"""
    # Car Price Prediction using Machine Learning

    ![Project Banner](https://img.shields.io/badge/CodeAlpha-Car%20Price%20Prediction-2d6a4f?style=for-the-badge)

    ## Introduction

    This repository predicts used-car prices from structured and semi-structured vehicle attributes. It is designed as a portfolio-grade ML project with modular code, feature engineering, tuning, diagnostics, and a reusable inference utility.

    ## Problem Statement

    Estimate a fair selling price for used cars based on vehicle characteristics, ownership history, and technical specifications.

    ## Dataset Description

    Source: Kaggle used car price dataset.

    Likely fields include:

    - `name`
    - `year`
    - `selling_price`
    - `km_driven`
    - `fuel`
    - `seller_type`
    - `transmission`
    - `owner`
    - `mileage`
    - `engine`
    - `max_power`
    - `torque`
    - `seats`

    ## Workflow

    1. Load and normalize the raw CSV
    2. Clean missing values, duplicates, and extreme outliers
    3. Engineer features such as brand and vehicle age
    4. Encode and scale features through a preprocessing pipeline
    5. Train multiple regressors with GridSearchCV
    6. Evaluate MAE, MSE, RMSE, and R²
    7. Save the best model and reusable prediction utility

    ## EDA Findings

    - Vehicle age and kilometers driven typically influence price negatively.
    - Power and engine capacity often correlate positively with selling price.
    - Brand effects matter, which is why categorical encoding is included in the pipeline.

    ## Model Performance

    Compared models:

    - Linear Regression
    - Random Forest Regressor
    - Gradient Boosting Regressor
    - XGBoost

    The winning model is saved as `models/car_price_model.pkl`.

    ## Screenshots Section

    Add generated visuals from:

    - `outputs/charts/correlation_heatmap.png`
    - `outputs/charts/actual_vs_predicted.png`
    - `outputs/charts/residual_plot.png`
    - `outputs/charts/feature_importance.png`

    ## Results

    The project produces a deployable regressor, evaluation reports, interpretability artifacts, and an inference-ready prediction script.

    ## Future Improvements

    - Add target transformation experiments
    - Introduce SHAP analysis for richer interpretability
    - Deploy the model as a REST API or Streamlit app

    ## Installation

    ```bash
    pip install -r requirements.txt
    ```

    ## Usage

    Place the Kaggle CSV inside `data/raw/`, then run:

    ```bash
    python main.py
    python predict_car_price.py --name "Maruti Swift Dzire VDI" --year 2018 --km-driven 45000 --fuel Diesel --seller-type Individual --transmission Manual --owner "First Owner" --mileage 28.4 --engine 1248 --max-power 74 --seats 5
    ```

    ## Author

    {AUTHOR}
    """
)


SALES_UTILS = dedent(
    """
    from __future__ import annotations

    import json
    import re
    from pathlib import Path
    from typing import Iterable

    import matplotlib.pyplot as plt
    import pandas as pd


    def ensure_directories(paths: Iterable[Path]) -> None:
        for path in paths:
            path.mkdir(parents=True, exist_ok=True)


    def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = [
            re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", col.strip().lower())).strip("_")
            for col in df.columns
        ]
        return df


    def detect_csv(data_dir: Path) -> Path:
        csv_files = sorted(data_dir.rglob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV file found in {data_dir}. Download the advertising dataset and place it inside data/raw/."
            )
        preferred = []
        for csv_path in csv_files:
            name = csv_path.name.lower()
            if "advertising" in name or "sales" in name:
                preferred.append(csv_path)
        return preferred[0] if preferred else csv_files[0]


    def save_figure(path: Path, title: str | None = None) -> None:
        if title:
            plt.title(title)
        plt.tight_layout()
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()


    def write_markdown(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content.rstrip() + "\\n", encoding="utf-8")


    def write_json(path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    """
)


SALES_CONFIG = dedent(
    """
    from __future__ import annotations

    from pathlib import Path


    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = PROJECT_ROOT / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    MODELS_DIR = PROJECT_ROOT / "models"
    OUTPUTS_DIR = PROJECT_ROOT / "outputs"
    CHARTS_DIR = OUTPUTS_DIR / "charts"
    REPORTS_DIR = OUTPUTS_DIR / "reports"
    PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
    MODEL_PATH = MODELS_DIR / "sales_prediction_model.pkl"
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    """
)


SALES_PIPELINE = dedent(
    """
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
    from src.utils import detect_csv, ensure_directories, normalise_columns, save_figure, write_json, write_markdown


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
        sns.barplot(data=contribution_df, x="feature", y="importance", palette="Set2")
        save_figure(CHARTS_DIR / "feature_importance.png", "Advertising Channel Contribution")

        best_channel = contribution_df.iloc[0]["feature"]

        ensure_directories([PROCESSED_DATA_DIR, REPORTS_DIR, PREDICTIONS_DIR])
        df.to_csv(PROCESSED_DATA_DIR / "advertising_cleaned.csv", index=False)
        metrics_df.to_csv(REPORTS_DIR / "model_metrics.csv", index=False)
        contribution_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
        write_json(
            PREDICTIONS_DIR / "sample_request.json",
            {"tv": 230.1, "radio": 37.8, "newspaper": 69.2},
        )
        joblib.dump({"model": best_model, "features": ["tv", "radio", "newspaper"]}, MODEL_PATH)

        report = dedent(
            f\"\"\"
            # Sales Prediction Report

            - Best model: **{best_model_name}**
            - Best-performing advertising platform: **{best_channel.title()}**

            ## Evaluation Summary

            {metrics_df.to_markdown(index=False)}

            ## Marketing Recommendations

            - Prioritize the highest-contributing channel in incremental budget tests.
            - Use radio and TV as strong primary levers when correlation and model importance align.
            - Treat newspaper spend as a secondary optimization area unless campaign context suggests otherwise.
            \"\"\"
        )
        write_markdown(REPORTS_DIR / "sales_prediction_report.md", report)

        return SalesArtifacts(cleaned_data=df, metrics=metrics_df, best_model_name=best_model_name, best_model=best_model)


    def run_pipeline() -> SalesArtifacts:
        ensure_directories([RAW_DATA_DIR, PROCESSED_DATA_DIR, CHARTS_DIR, REPORTS_DIR, PREDICTIONS_DIR, MODEL_PATH.parent])
        df = clean_dataset(load_dataset())
        create_eda(df)
        return train_and_evaluate(df)
    """
)


SALES_MAIN = dedent(
    """
    from __future__ import annotations

    from src.pipeline import run_pipeline


    def main() -> None:
        artifacts = run_pipeline()
        print(f"Best model: {artifacts.best_model_name}")
        print("Saved model: models/sales_prediction_model.pkl")
        print("Generated charts and reports under outputs/.")


    if __name__ == "__main__":
        main()
    """
)


SALES_PREDICT = dedent(
    """
    from __future__ import annotations

    import argparse
    import json

    import joblib
    import pandas as pd

    from src.config import MODEL_PATH


    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Predict product sales from advertising spend.")
        parser.add_argument("--tv", type=float, required=True)
        parser.add_argument("--radio", type=float, required=True)
        parser.add_argument("--newspaper", type=float, required=True)
        return parser


    def main() -> None:
        args = build_parser().parse_args()
        bundle = joblib.load(MODEL_PATH)
        frame = pd.DataFrame([{"tv": args.tv, "radio": args.radio, "newspaper": args.newspaper}])
        prediction = bundle["model"].predict(frame)[0]
        print(json.dumps({"predicted_sales": round(float(prediction), 2)}, indent=2))


    if __name__ == "__main__":
        main()
    """
)


SALES_DATA_README = dedent(
    """
    Place the Advertising CSV downloaded from Kaggle in this folder.

    Expected columns usually include:

    - `TV`
    - `Radio`
    - `Newspaper`
    - `Sales`
    """
)


SALES_PORTFOLIO = dedent(
    """
    # Portfolio Assets

    ## GitHub Repository Description

    End-to-end advertising sales prediction project with EDA, regression benchmarking, feature contribution analysis, and marketing-focused recommendations.

    ## Project Highlights

    - Built a regression workflow for estimating sales from advertising spend.
    - Compared linear and tree-based models using business-friendly metrics.
    - Converted technical findings into ROI-style marketing recommendations.

    ## Key Learnings

    - Simpler datasets still benefit from clean engineering structure and automated outputs.
    - Standardized model comparison helps explain which channels drive business value.
    - Good portfolio projects combine predictive modeling with actionable recommendations.

    ## Technologies Used

    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Scikit-learn
    - Joblib

    ## Results Summary

    The pipeline trains Linear Regression, Random Forest, and Gradient Boosting models, evaluates them using MAE, RMSE, and R², and highlights which advertising platform contributes most to predicted sales.

    ## Recruiter-Friendly Description

    Built a professional machine learning regression repository that estimates sales from advertising spend across TV, radio, and newspaper channels. The project demonstrates data validation, feature contribution analysis, model benchmarking, and business-focused recommendation writing.

    ## LinkedIn Project Description

    I developed a Sales Prediction project using Python and machine learning as part of my CodeAlpha Data Science Internship. The goal was to understand how advertising spend across TV, radio, and newspaper channels impacts product sales. I cleaned and validated the dataset, created exploratory visualizations, and trained multiple regression models including Linear Regression, Random Forest, and Gradient Boosting. I evaluated performance using MAE, RMSE, and R² score, then identified the strongest-performing model and analyzed channel-level contribution through feature importance and coefficient-based interpretation. To make the repository more industry-ready, I structured it into reusable modules, generated automated reports, saved the model for future inference, and added a CLI prediction script. This project helped me connect predictive modeling with business communication by turning model results into practical marketing and budget allocation recommendations.

    ## Resume Bullet Points

    - Built a sales forecasting pipeline using advertising spend data across TV, radio, and newspaper channels.
    - Compared Linear Regression, Random Forest, and Gradient Boosting using MAE, RMSE, and R² evaluation metrics.
    - Automated chart generation for correlation analysis, spend-vs-sales scatter plots, and feature contribution ranking.
    - Saved the best-performing model and created a CLI prediction script for future sales estimation.
    - Translated model outputs into business-facing ROI insights and marketing recommendations for channel prioritization.

    ## GitHub Topics

    - sales-prediction
    - marketing-analytics
    - regression-analysis
    - data-visualization
    - scikit-learn
    - predictive-modeling
    - python-project
    - advertising-analytics
    - portfolio-project
    - codealpha
    """
)


SALES_README = dedent(
    f"""
    # Sales Prediction using Python

    ![Project Banner](https://img.shields.io/badge/CodeAlpha-Sales%20Prediction-b23a48?style=for-the-badge)

    ## Introduction

    This project predicts product sales from advertising spend and translates the modeling results into marketing-friendly insights. It is designed as a polished GitHub repository with clean code, charts, saved artifacts, and clear documentation.

    ## Problem Statement

    Estimate sales from advertising budgets across TV, radio, and newspaper channels while identifying which platform contributes most to growth.

    ## Dataset Description

    Source: Kaggle Advertising CSV dataset.

    Typical columns:

    - `TV`
    - `Radio`
    - `Newspaper`
    - `Sales`

    ## Workflow

    1. Load and validate the advertising dataset
    2. Clean missing values and duplicate rows
    3. Generate correlation, scatter, and trend visuals
    4. Train multiple regression models
    5. Compare MAE, RMSE, and R²
    6. Save the best model and summarize marketing recommendations

    ## EDA Findings

    - TV and radio often show stronger relationships with sales than newspaper spend.
    - Correlation analysis highlights the dominant advertising levers.
    - Feature importance helps translate ML findings into budget insights.

    ## Model Performance

    The project compares:

    - Linear Regression
    - Random Forest
    - Gradient Boosting

    The winning model is stored as `models/sales_prediction_model.pkl`.

    ## Screenshots Section

    Add generated visuals from:

    - `outputs/charts/correlation_heatmap.png`
    - `outputs/charts/tv_vs_sales.png`
    - `outputs/charts/radio_vs_sales.png`
    - `outputs/charts/feature_importance.png`

    ## Results

    The repository produces a reusable regression model, platform contribution insights, and marketer-friendly recommendations for advertising spend allocation.

    ## Future Improvements

    - Add confidence intervals for predictions
    - Track experiments with multiple feature transformations
    - Deploy a lightweight dashboard for campaign planning

    ## Installation

    ```bash
    pip install -r requirements.txt
    ```

    ## Usage

    Place the Kaggle CSV inside `data/raw/`, then run:

    ```bash
    python main.py
    python predict_sales.py --tv 230.1 --radio 37.8 --newspaper 69.2
    ```

    ## Author

    {AUTHOR}
    """
)


def create_common_structure(project_root: Path, notebook_payload: dict, files: dict[str, str]) -> None:
    directories = [
        project_root / "data" / "raw",
        project_root / "data" / "processed",
        project_root / "notebooks",
        project_root / "src",
        project_root / "models",
        project_root / "outputs" / "charts",
        project_root / "outputs" / "reports",
        project_root / "outputs" / "predictions",
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    for keep_dir in directories:
        if keep_dir.name in {"raw", "processed", "models", "charts", "reports", "predictions"}:
            write_text(keep_dir / ".gitkeep", "")

    write_text(project_root / ".gitignore", COMMON_GITIGNORE)
    write_text(project_root / "requirements.txt", COMMON_REQUIREMENTS)
    write_text(project_root / "LICENSE", LICENSE_TEXT)
    write_json(project_root / "notebooks" / "01_project_walkthrough.ipynb", notebook_payload)

    for relative_path, content in files.items():
        write_text(project_root / relative_path, content)


def create_iris_project() -> None:
    project_root = ROOT / "CodeAlpha_Iris_Flower_Classification"
    notebook = make_notebook(
        "Iris Flower Classification Notebook",
        "This notebook mirrors the production pipeline and keeps the workflow easy to demonstrate during reviews or interviews.",
        [
            "from src.pipeline import run_pipeline",
            "",
            "artifacts = run_pipeline()",
            "artifacts.metrics",
        ],
    )
    files = {
        "README.md": IRIS_README,
        "main.py": IRIS_MAIN,
        "predict_iris.py": IRIS_PREDICT,
        "data/raw/README.md": IRIS_DATA_README,
        "src/__init__.py": "",
        "src/config.py": IRIS_CONFIG,
        "src/utils.py": IRIS_UTILS,
        "src/pipeline.py": IRIS_PIPELINE,
        "outputs/reports/portfolio_assets.md": IRIS_PORTFOLIO,
    }
    create_common_structure(project_root, notebook, files)


def create_unemployment_project() -> None:
    project_root = ROOT / "CodeAlpha_Unemployment_Analysis"
    notebook = make_notebook(
        "Unemployment Analysis Notebook",
        "This notebook calls the same reusable analysis pipeline that powers the script-based project flow.",
        [
            "from src.pipeline import run_pipeline",
            "",
            "artifacts = run_pipeline()",
            "artifacts.cleaned_data.head()",
        ],
    )
    files = {
        "README.md": UNEMPLOYMENT_README,
        "main.py": UNEMPLOYMENT_MAIN,
        "predict_unemployment_rate.py": UNEMPLOYMENT_PREDICT,
        "data/raw/README.md": UNEMPLOYMENT_DATA_README,
        "src/__init__.py": "",
        "src/config.py": UNEMPLOYMENT_CONFIG,
        "src/utils.py": UNEMPLOYMENT_UTILS,
        "src/pipeline.py": UNEMPLOYMENT_PIPELINE,
        "outputs/reports/portfolio_assets.md": UNEMPLOYMENT_PORTFOLIO,
        "outputs/reports/unemployment_report.md": "# Unemployment Analysis Report\\n\\nRun `python main.py` to refresh this report with dataset-driven insights.\\n",
    }
    create_common_structure(project_root, notebook, files)


def create_car_project() -> None:
    project_root = ROOT / "CodeAlpha_Car_Price_Prediction"
    notebook = make_notebook(
        "Car Price Prediction Notebook",
        "This notebook demonstrates the same regression workflow used by the production-style Python scripts.",
        [
            "from src.pipeline import run_pipeline",
            "",
            "artifacts = run_pipeline()",
            "artifacts.metrics",
        ],
    )
    files = {
        "README.md": CAR_README,
        "main.py": CAR_MAIN,
        "predict_car_price.py": CAR_PREDICT,
        "data/raw/README.md": CAR_DATA_README,
        "src/__init__.py": "",
        "src/config.py": CAR_CONFIG,
        "src/utils.py": CAR_UTILS,
        "src/pipeline.py": CAR_PIPELINE,
        "outputs/reports/portfolio_assets.md": CAR_PORTFOLIO,
    }
    create_common_structure(project_root, notebook, files)


def create_sales_project() -> None:
    project_root = ROOT / "CodeAlpha_Sales_Prediction"
    notebook = make_notebook(
        "Sales Prediction Notebook",
        "This notebook wraps the modular training pipeline and makes the project easy to explain in interviews and demos.",
        [
            "from src.pipeline import run_pipeline",
            "",
            "artifacts = run_pipeline()",
            "artifacts.metrics",
        ],
    )
    files = {
        "README.md": SALES_README,
        "main.py": SALES_MAIN,
        "predict_sales.py": SALES_PREDICT,
        "data/raw/README.md": SALES_DATA_README,
        "src/__init__.py": "",
        "src/config.py": SALES_CONFIG,
        "src/utils.py": SALES_UTILS,
        "src/pipeline.py": SALES_PIPELINE,
        "outputs/reports/portfolio_assets.md": SALES_PORTFOLIO,
    }
    create_common_structure(project_root, notebook, files)


def main() -> None:
    write_text(ROOT / "README.md", root_readme())
    create_iris_project()
    create_unemployment_project()
    create_car_project()
    create_sales_project()
    print("Generated CodeAlpha internship projects successfully.")


if __name__ == "__main__":
    main()
