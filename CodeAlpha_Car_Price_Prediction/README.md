
# Car Price Prediction using Machine Learning

![Project Banner](https://img.shields.io/badge/CodeAlpha-Car%20Price%20Prediction-2d6a4f?style=for-the-badge)

## Introduction

This repository predicts used-car resale prices from the actual `car data.csv` dataset structure provided in the Kaggle source. It is designed as a portfolio-grade ML project with modular code, feature engineering, diagnostics, and a reusable inference utility.

## Problem Statement

Estimate a fair selling price for used cars based on vehicle characteristics, ownership history, and technical specifications.

## Dataset Description

Source: Kaggle used car price dataset.

The downloaded dataset contains these fields:

- `Car_Name`
- `year`
- `selling_price`
- `present_price`
- `driven_kms`
- `fuel_type`
- `selling_type`
- `transmission`
- `owner`

## Workflow

1. Load and normalize the raw CSV
2. Clean duplicates, normalize column names, and validate the schema
3. Engineer features such as brand and vehicle age
4. Encode and scale features through a preprocessing pipeline
5. Train multiple regressors with model selection
6. Evaluate MAE, MSE, RMSE, and R2
7. Save the best model and reusable prediction utility

## EDA Findings

- Present price is the strongest signal for resale value in this dataset.
- Vehicle age and driven kilometers typically influence selling price negatively.
- Brand, fuel type, and transmission provide useful categorical context.

## Model Performance

Compared models:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost

The winning model is saved as `models/car_price_model.pkl`.

## Generated Visuals

Running the pipeline generates visuals such as:

- `outputs/charts/correlation_heatmap.png`
- `outputs/charts/present_price_vs_selling_price.png`
- `outputs/charts/driven_kms_vs_price.png`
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
python predict_car_price.py --car-name ritz --year 2014 --present-price 5.59 --driven-kms 27000 --fuel-type Petrol --selling-type Dealer --transmission Manual --owner 0
```

## Author

Mahendra Gurjar
