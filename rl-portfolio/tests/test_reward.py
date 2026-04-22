"""Reward function unit tests."""

import numpy as np
import pytest

from rewards.reward import compute_reward, compute_return_only_reward


def test_positive_return_positive_reward():
    r = compute_reward(log_return=0.01, portfolio_vol=0.0, turnover=0.0)
    assert r > 0


def test_zero_return_zero_vol_zero_turnover():
    r = compute_reward(log_return=0.0, portfolio_vol=0.0, turnover=0.0)
    assert abs(r) < 1e-6


def test_high_turnover_reduces_reward():
    r_low = compute_reward(0.005, 0.01, turnover=0.0)
    r_high = compute_reward(0.005, 0.01, turnover=1.0)
    assert r_high < r_low


def test_high_vol_reduces_reward():
    r_low_vol = compute_reward(0.005, portfolio_vol=0.0, turnover=0.0)
    r_high_vol = compute_reward(0.005, portfolio_vol=1.0, turnover=0.0)
    assert r_high_vol < r_low_vol


def test_negative_return_negative_reward():
    r = compute_reward(log_return=-0.05, portfolio_vol=0.0, turnover=0.0)
    assert r < 0


def test_reward_scaled_by_100():
    raw = np.log1p(0.01)
    r = compute_reward(log_return=0.01, portfolio_vol=0.0, turnover=0.0)
    np.testing.assert_allclose(r, raw * 100, rtol=1e-5)


def test_return_only_reward():
    r = compute_return_only_reward(log_return=0.01)
    np.testing.assert_allclose(r, np.log1p(0.01) * 100, rtol=1e-5)


def test_max_drawdown_equivalent():
    # very large negative return should give strongly negative reward
    r = compute_reward(log_return=-0.5, portfolio_vol=0.0, turnover=0.0)
    assert r < -50  # scaled by 100


def test_custom_lambda_kappa():
    r1 = compute_reward(0.005, 0.1, 0.2, lambda_risk=0.0, kappa_turnover=0.0)
    r2 = compute_reward(0.005, 0.1, 0.2, lambda_risk=1.0, kappa_turnover=1.0)
    assert r2 < r1
