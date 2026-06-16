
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
5. Compare MAE, RMSE, and R2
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

## Generated Visuals

Running the pipeline generates visuals such as:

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

Mahendra Gurjar
