"""Regression checks for evaluation, data causality, cache validity and seed-level summaries."""
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from omar.data.real import load_sunspots
from omar.metrics import decayed_average, evaluate
from omar.pipeline import stream_fingerprint


def test_project_decay_uses_zero_initialization_and_only_evaluation_window():
    loss = np.array([999.0, 2.0, 4.0, 8.0, 999.0])
    result = decayed_average(loss, 1, 4, beta=0.5)
    np.testing.assert_allclose(result[1:4], [1.0, 2.5, 5.25])
    assert np.isnan(result[[0, 4]]).all()


def test_regret_references_use_only_the_evaluation_window():
    # Two experts exchange quality; the best per-segment reference differs from the fixed one.
    errors = np.array([[1000, 0], [1, 4], [2, 3], [5, 1], [4, 2]], dtype=float)
    scores = evaluate(np.array([999, 2, 2, 2, 2], dtype=float), errors,
                      np.array([0, 0, 0, 1, 1]), 1, 5)
    assert scores == dict(cum_mse=2.0, regret_best=-2.0, regret_segment=2.0, regret_step=2.0)


def test_sunspots_retains_provisional_months_without_future_imputation(tmp_path):
    p = tmp_path / "sunspots.csv"
    p.write_text("2026;1;0;-1;0;0;1\n2026;2;0;10;0;0;1\n"
                 "2026;3;0;-1;0;0;1\n2026;4;0;20;0;0;0\n", encoding="utf-8")
    values, _ = load_sunspots(p)
    np.testing.assert_array_equal(values[:, 0], [10, 10, 20])


def test_cache_changes_with_observations_and_numerical_settings():
    x = np.arange(30, dtype=float).reshape(10, 3)
    original = stream_fingerprint(x, 8, 0.99, 1e-3, 1e-4)
    assert original == stream_fingerprint(np.asfortranarray(x), 8, 0.99, 1e-3, 1e-4)
    changed = x.copy()
    changed[-1, 0] += 1
    assert original != stream_fingerprint(changed, 8, 0.99, 1e-3, 1e-4)
    assert original != stream_fingerprint(x, 8, 0.99, 1e-3, 1e-3)


@pytest.fixture
def ablation_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments"))
    return importlib.import_module("06_ablation")


def test_ablation_join_preserves_independent_seeds(ablation_module):
    rows = []
    for ablation, baseline in [("features", 10.0), ("K", 20.0)]:
        for seed, change in enumerate([0.1, 0.2, 0.3]):
            common = dict(ablation=ablation, dataset="example", seed=seed, job_setting="")
            rows.append(dict(common, method="alg1", setting="", cum_mse=baseline))
            rows.append(dict(common, method="proposed", setting="variant", cum_mse=baseline * (1 + change)))
    raw = pd.DataFrame(rows)
    joined = ablation_module.with_rel_to_alg1(raw)
    assert len(joined) == len(raw)
    for _, g in joined[joined.method == "proposed"].groupby("ablation"):
        assert g.seed.nunique() == len(g) == 3
        assert g.rel_vs_alg1_pct.std(ddof=1) == pytest.approx(10.0)


def test_ablation_join_rejects_conflicting_baselines(ablation_module):
    common = dict(ablation="features", dataset="example", seed=0, job_setting="", setting="", method="alg1")
    with pytest.raises(ValueError, match="Conflicting"):
        ablation_module.with_rel_to_alg1(pd.DataFrame([dict(common, cum_mse=1), dict(common, cum_mse=2)]))
