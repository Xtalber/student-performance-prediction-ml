"""Data loader for Student Performance Prediction (UCI Student Performance)."""
from pathlib import Path
import zipfile
import pandas as pd
import requests

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    base = Path(data_dir) if data_dir else Path("data/raw")
    base.mkdir(parents=True, exist_ok=True)
    csv_path = base / "student-mat.csv"
    if not csv_path.exists():
        zip_path = base / "student.zip"
        if not zip_path.exists():
            resp = requests.get(URL, timeout=60)
            resp.raise_for_status()
            zip_path.write_bytes(resp.content)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extract("student-mat.csv", base)
    df = pd.read_csv(csv_path, sep=";")
    return df, "G3"
