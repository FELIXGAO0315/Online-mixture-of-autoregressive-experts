"""Validate complete experiment coverage and record a portable reproduction manifest."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config
from .data.real import ensure_real_data
from .metrics import METRICS
from .pipeline import ALL_ONLINE_METHODS, REFERENCES


def validate_outputs(quick: bool = False) -> dict:
    """Fail instead of silently reporting incomplete datasets, seeds or invalid metrics."""
    main = pd.read_csv(config.OUT_MAIN / "tables" / "main_results_long.csv")
    abl = pd.read_csv(config.OUT_ABLATION / "tables" / "ablation_results_long.csv", keep_default_na=False)
    expected = {(k, s, m) for k in config.DATASETS for s in config.SEEDS
                for m in ALL_ONLINE_METHODS + REFERENCES}
    actual = set(main[["dataset", "seed", "method"]].itertuples(index=False, name=None))
    if actual != expected or len(main) != len(expected):
        raise ValueError("Main results have missing, duplicate or unexpected dataset/seed/method rows")
    if set(abl.ablation) != {"L", "lam", "K", "features", "replay", "lrwd", "topk", "nonar"}:
        raise ValueError("Missing or unexpected ablation families")
    groups = ["ablation", "dataset", "job_setting", "setting", "method"]
    if abl.duplicated(groups + ["seed"]).any():
        raise ValueError("Duplicate seed observations in raw ablation results")
    seeds = {0} if quick else set(config.SEEDS)
    for key, group in abl.groupby(groups, dropna=False):
        if set(group.seed) != seeds:
            raise ValueError(f"Incomplete ablation seeds: {key}")
    for label, frame in (("main", main), ("ablation", abl)):
        if not np.isfinite(frame[list(METRICS)].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite {label} metrics")
    # Every main table must have its accompanying plots, including all oracle references.
    for group in ("synthetic_n1", "synthetic_n3", "real"):
        for stem in ("error_curves", "regret_curves", "regret_to_segment"):
            for ext in ("png", "pdf"):
                path = config.OUT_MAIN / "figures" / f"{stem}_{group}.{ext}"
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"Missing figure: {path}")
    ensure_real_data()
    return dict(main_rows=len(main), ablation_rows=len(abl), main_seeds=list(config.SEEDS),
                ablation_seeds=sorted(seeds), finite_metrics=True, unique_seed_observations=True)


def write_manifest(validation: dict, elapsed_seconds: float) -> None:
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    sources = sorted(p for directory in ("omar", "experiments", "tests")
                     for p in (config.ROOT / directory).rglob("*.py"))
    packages = ["numpy", "scipy", "pandas", "matplotlib", "torch", "pytest"]
    manifest = dict(
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=round(elapsed_seconds, 2),
        python=sys.version, platform=platform.platform(),
        packages={name: importlib.metadata.version(name) for name in packages},
        source_sha256={p.relative_to(config.ROOT).as_posix(): digest(p) for p in sources},
        data=json.loads((config.DATA_SNAPSHOTS / "manifest.json").read_text(encoding="utf-8")),
        hparams_sha256=digest(config.OUT_TUNING / "hparams.json"),
        result_sha256={p.relative_to(config.OUTPUTS).as_posix(): digest(p)
                       for p in sorted(config.OUTPUTS.glob("*/tables/*.csv"))},
        validation=validation,
    )
    (config.OUTPUTS / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
