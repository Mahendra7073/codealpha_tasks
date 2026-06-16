
from __future__ import annotations

from src.pipeline import run_pipeline


def main() -> None:
    artifacts = run_pipeline()
    print(f"Best model: {artifacts.best_model_name}")
    print("Saved model: models/sales_prediction_model.pkl")
    print("Generated charts and reports under outputs/.")


if __name__ == "__main__":
    main()
