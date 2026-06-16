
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
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run `python main.py` first.")
    bundle = joblib.load(MODEL_PATH)
    frame = pd.DataFrame([{"tv": args.tv, "radio": args.radio, "newspaper": args.newspaper}])
    prediction = bundle["model"].predict(frame)[0]
    print(json.dumps({"predicted_sales": round(float(prediction), 2)}, indent=2))


if __name__ == "__main__":
    main()
