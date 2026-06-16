
# CodeAlpha Data Science Internship Projects

This repository is a consolidated portfolio of four CodeAlpha data science internship projects. Each project is organized as a self-contained machine learning or analytics workspace with source code, datasets, notebooks, reports, and inference utilities ready for review.

## Projects Included

1. `CodeAlpha_Iris_Flower_Classification` - multi-model classification for Iris species prediction.
2. `CodeAlpha_Unemployment_Analysis` - unemployment trend analysis and reporting for India.
3. `CodeAlpha_Car_Price_Prediction` - regression pipeline for used car price estimation.
4. `CodeAlpha_Sales_Prediction` - advertising spend analysis and sales forecasting.

## Repository Structure

Each project folder contains the core assets expected in a recruiter-friendly submission:

- `main.py` entry point for pipeline execution
- `predict_*.py` inference or analysis helper script
- `src/` package with modular pipeline code
- `data/raw/` and `data/processed/` datasets where required
- `notebooks/` for walkthroughs and EDA
- `outputs/` for charts, metrics, and reports
- `requirements.txt` for reproducible environment setup
- project-level `README.md` documentation

## How To Run

Install dependencies inside the project you want to execute, then run the main pipeline:

```bash
cd CodeAlpha_Iris_Flower_Classification
pip install -r requirements.txt
python main.py
```

Repeat the same pattern for the other project folders. Each project is designed to detect the required dataset from its `data/raw/` directory.

## Data Notes

The repository includes the prepared datasets and cleaned data artifacts needed for review. If you refresh the raw Kaggle data, keep the file names aligned with the project README instructions so the pipelines continue to run without code changes.

## Recreate The Portfolio

If you need to regenerate the project scaffolding, use:

```bash
python generate_codealpha_projects.py
```

## Maintainer

Mahendra Gurjar
