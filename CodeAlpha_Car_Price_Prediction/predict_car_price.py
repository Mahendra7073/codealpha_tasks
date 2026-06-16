
from __future__ import annotations

import argparse
import json

import joblib

from src.config import MODEL_PATH
from src.pipeline import predict_car_price


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict used car selling price from the car data.csv schema.")
    parser.add_argument("--car-name", required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--present-price", type=float, required=True)
    parser.add_argument("--driven-kms", type=float, required=True)
    parser.add_argument("--fuel-type", required=True)
    parser.add_argument("--selling-type", required=True)
    parser.add_argument("--transmission", required=True)
    parser.add_argument("--owner", type=int, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run `python main.py` first.")
    bundle = joblib.load(MODEL_PATH)
    request_payload = {
        "car_name": args.car_name,
        "year": args.year,
        "present_price": args.present_price,
        "driven_kms": args.driven_kms,
        "fuel_type": args.fuel_type,
        "selling_type": args.selling_type,
        "transmission": args.transmission,
        "owner": args.owner,
    }
    prediction = predict_car_price(bundle, request_payload)
    print(json.dumps({"predicted_selling_price": round(prediction, 2)}, indent=2))


if __name__ == "__main__":
    main()
