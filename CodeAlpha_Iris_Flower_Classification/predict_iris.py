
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
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run `python main.py` first.")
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
