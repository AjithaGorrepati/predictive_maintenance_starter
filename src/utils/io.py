import json
from pathlib import Path
import numpy as np
import pandas as pd

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def save_threshold(path: Path, value: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"threshold": value}, f)

def load_threshold(path: Path) -> float:
    with open(path) as f:
        return json.load(f)["threshold"]

def save_windows(path: Path, windows: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, windows)

def load_windows(path: Path) -> np.ndarray:
    return np.load(path)

def save_scores(path: Path, df: pd.DataFrame):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
