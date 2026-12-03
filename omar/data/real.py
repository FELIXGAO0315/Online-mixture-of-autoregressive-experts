"""Load and verify the pinned ETTh1 and SILSO monthly sunspot snapshots."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config


def ensure_real_data() -> None:
    """Verify the bundled full-length snapshots without downloading mutable live data."""
    manifest = json.loads((config.DATA_SNAPSHOTS / "manifest.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        path = config.DATA_SNAPSHOTS / item["name"]
        if not path.exists():
            raise FileNotFoundError(f"Missing pinned data snapshot: {path}. Restore data/snapshots/ from the repository.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Data snapshot hash mismatch: {path}. Restore the bundled snapshot before reproducing results.")


def load_etth1(path: Path = config.ETTH1_FILE) -> tuple[np.ndarray, list[str]]:
    """ETTh1: hourly, 7 channels; the ``date`` column is dropped."""
    df = pd.read_csv(path)
    df = df.drop(columns=["date"])
    return np.ascontiguousarray(df.to_numpy(dtype=float)), list(df.columns)


def load_sunspots(path: Path = config.SUNSPOT_FILE) -> tuple[np.ndarray, list[str]]:
    """SILSO monthly mean total sunspot number (semicolon separated, column 4 = value).

    Use every month in the pinned snapshot, including provisional values (column 7 = 0).
    Missing values are marked -1; forward-fill only. Leading missing months are dropped because
    filling them from a later observation would look ahead.
    """
    df = pd.read_csv(path, sep=";", header=None)
    x = df.iloc[:, 3].to_numpy(dtype=float)
    x[x < 0] = np.nan
    x = pd.Series(x).ffill().dropna().to_numpy()
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Sunspot snapshot has no usable finite observations")
    return np.ascontiguousarray(x[:, None]), ["sunspot_number"]
