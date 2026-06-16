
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

## Generated Visuals

Running the pipeline generates visuals such as:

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

Mahendra Gurjar
