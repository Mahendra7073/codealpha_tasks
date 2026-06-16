
from __future__ import annotations

from dataclasses import dataclass

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression

from src.config import CHARTS_DIR, MODEL_PATH, PREDICTIONS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR
from src.utils import detect_csv, dump_joblib, ensure_directories, normalise_columns, save_figure, write_csv, write_json, write_markdown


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
        sns.barplot(
            data=top_states,
            x="estimated_unemployment_rate_pct",
            y="state",
            hue="state",
            palette="Reds_r",
            legend=False,
        )
        save_figure(CHARTS_DIR / "top_10_states.png", "Top 10 States by Average Unemployment")

        plt.figure(figsize=(11, 6))
        sns.barplot(
            data=bottom_states,
            x="estimated_unemployment_rate_pct",
            y="state",
            hue="state",
            palette="Greens",
            legend=False,
        )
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
        sns.barplot(
            data=region_summary,
            x="estimated_unemployment_rate_pct",
            y="region_group",
            hue="region_group",
            palette="magma",
            legend=False,
        )
        save_figure(CHARTS_DIR / "region_wise_analysis.png", "Region-wise Average Unemployment")

    covid_summary = (
        df.groupby("covid_period", as_index=False)["estimated_unemployment_rate_pct"]
        .mean()
        .sort_values("estimated_unemployment_rate_pct", ascending=False)
    )
    plt.figure(figsize=(8, 5))
    sns.barplot(
        data=covid_summary,
        x="covid_period",
        y="estimated_unemployment_rate_pct",
        hue="covid_period",
        palette="Set2",
        legend=False,
    )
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
    dump_joblib(MODEL_PATH, bundle)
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

    report = f"""# Unemployment Analysis Report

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
"""
    write_markdown(REPORTS_DIR / "unemployment_report.md", report)
    return insights


def run_pipeline() -> AnalysisArtifacts:
    ensure_directories([RAW_DATA_DIR, PROCESSED_DATA_DIR, CHARTS_DIR, REPORTS_DIR, PREDICTIONS_DIR, MODEL_PATH.parent])
    df = clean_dataset(load_dataset())
    write_csv(PROCESSED_DATA_DIR / "unemployment_cleaned.csv", df)
    create_visuals(df)
    summary = generate_report(df)
    write_json(PREDICTIONS_DIR / "analysis_summary.json", summary)
    build_forecaster(df)
    return AnalysisArtifacts(cleaned_data=df, summary=summary)
