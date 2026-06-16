
from __future__ import annotations

from src.pipeline import run_pipeline


def main() -> None:
    artifacts = run_pipeline()
    print(f"Best model: {artifacts.best_model_name}")
    print("Saved model: models/car_price_model.pkl")
    print("Reports and charts saved under outputs/.")


if __name__ == "__main__":
    main()
