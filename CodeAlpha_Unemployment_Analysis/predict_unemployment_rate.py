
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
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run `python main.py` first.")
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
