
from __future__ import annotations

from src.pipeline import run_pipeline


def main() -> None:
    artifacts = run_pipeline()
    print("Unemployment analysis completed.")
    print(f"Processed rows: {len(artifacts.cleaned_data)}")
    print("Report saved to outputs/reports/unemployment_report.md")


if __name__ == "__main__":
    main()
