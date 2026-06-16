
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

## Generated Visuals

Running the pipeline generates charts such as:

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

Mahendra Gurjar
