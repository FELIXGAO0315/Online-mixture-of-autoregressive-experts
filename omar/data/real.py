"""Real-data loaders (ETTh1, SILSO monthly sunspots) and the download helper."""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config


def download(url: str, dest: Path, force: bool = False) -> Path:
    """Download ``url`` to ``dest`` unless it already exists."""
    dest = Path(dest)
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "omar-course-project/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dest.write_bytes(resp.read())
    return dest


def ensure_real_data(force: bool = False) -> None:
    """Verify the bundled full-length snapshots. Never silently replace them with live data.

    A download is only a fallback for an absent snapshot, and must match its recorded hash.
    """
    manifest = json.loads((config.DATA_SNAPSHOTS / "manifest.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        path = config.DATA_SNAPSHOTS / item["name"]
        if force:
            raise ValueError("Snapshots are pinned; update the snapshot and manifest explicitly, then rerun all experiments")
        if not path.exists():
            download(item["source_url"], path)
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
