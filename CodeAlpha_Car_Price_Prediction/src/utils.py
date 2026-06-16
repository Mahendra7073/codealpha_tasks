
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import joblib
import pandas as pd


def ensure_directories(paths: Iterable[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [
        re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", col.strip().lower())).strip("_")
        for col in df.columns
    ]
    return df


def detect_csv(data_dir: Path) -> Path:
    csv_files = sorted(data_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV file found in {data_dir}. Download the used-car dataset and place it inside data/raw/."
        )
    preferred = []
    for csv_path in csv_files:
        name = csv_path.name.lower()
        if "car" in name or "used" in name:
            preferred.append(csv_path)
    return preferred[0] if preferred else csv_files[0]


def extract_first_number(value: object) -> float | None:
    if pd.isna(value):
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", str(value).replace(",", ""))
    return float(match.group()) if match else None


def save_figure(path: Path, title: str | None = None) -> None:
    import matplotlib.pyplot as plt

    if title:
        plt.title(title)
    plt.tight_layout()
    _retry_file_operation(lambda: plt.savefig(path, dpi=300, bbox_inches="tight"))
    plt.close()


def write_markdown(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _retry_file_operation(lambda: path.write_text(content.rstrip() + "\n", encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _retry_file_operation(lambda: path.write_text(json.dumps(payload, indent=2), encoding="utf-8"))


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _retry_file_operation(lambda: frame.to_csv(path, index=False))


def dump_joblib(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _retry_file_operation(lambda: joblib.dump(payload, path))


def _retry_file_operation(operation: Callable[[], Any], attempts: int = 5, delay_seconds: float = 0.2) -> None:
    last_error: PermissionError | None = None
    for attempt in range(attempts):
        try:
            operation()
            return
        except PermissionError as exc:
            last_error = exc
            if attempt == attempts - 1:
                break
            time.sleep(delay_seconds * (attempt + 1))
    if last_error is not None:
        raise last_error
