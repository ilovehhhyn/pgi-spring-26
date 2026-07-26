"""Kalman filter output shape and quality checks."""

import numpy as np
import pandas as pd
import pytest

from features.kalman import fit_kf_trend, normalize_kf_features


def _make_log_prices(T=300, N=5, seed=42):
    rng = np.random.default_rng(seed)
    log_returns = rng.normal(0.0003, 0.01, size=(T, N))
    log_prices = np.cumsum(log_returns, axis=0)
    dates = pd.date_range("2010-01-01", periods=T, freq="B")
    return pd.DataFrame(log_prices, index=dates, columns=[f"A{i}" for i in range(N)])


def test_output_shape():
    log_prices = _make_log_prices(T=300, N=5)
    train_end = "2013-12-31"
    kf_features, kf_params = fit_kf_trend(log_prices, train_end, n_em_iter=3)
    assert kf_features.shape == (300, 5, 2), f"Expected (300,5,2), got {kf_features.shape}"


def test_params_per_asset():
    log_prices = _make_log_prices(T=300, N=5)
    _, kf_params = fit_kf_trend(log_prices, "2013-12-31", n_em_iter=3)
    assert set(kf_params.keys()) == set(log_prices.columns)
    for asset, params in kf_params.items():
        assert "transition_covariance" in params
        assert "observation_covariance" in params


def test_trend_smoother_than_raw():
    """KF trend should have lower variance than raw log-return increments."""
    log_prices = _make_log_prices(T=300, N=5)
    kf_features, _ = fit_kf_trend(log_prices, "2013-12-31", n_em_iter=3)
    raw_diff = np.diff(log_prices.values, axis=0)
    kf_trend = kf_features[:, :, 0]

    raw_var = np.var(raw_diff)
    kf_var = np.var(np.diff(kf_trend, axis=0))
    assert kf_var < raw_var, "KF trend should be smoother than raw differences"


def test_normalize_shape_and_zero_mean():
    log_prices = _make_log_prices(T=300, N=5)
    kf_features, _ = fit_kf_trend(log_prices, "2013-12-31", n_em_iter=3)
    train_end_idx = 200
    norm, stats = normalize_kf_features(kf_features, train_end_idx)

    assert norm.shape == kf_features.shape
    train_norm = norm[:train_end_idx + 1]
    np.testing.assert_allclose(train_norm.mean(axis=0), 0.0, atol=1e-4)


def test_uncertainty_nonnegative():
    log_prices = _make_log_prices(T=300, N=5)
    kf_features, _ = fit_kf_trend(log_prices, "2013-12-31", n_em_iter=3)
    assert (kf_features[:, :, 1] >= 0).all(), "Uncertainty (variance) must be non-negative"
