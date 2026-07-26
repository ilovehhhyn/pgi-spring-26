"""Equal-weight, mean-variance, and buy-and-hold baselines."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def equal_weight_baseline(
    prices: pd.DataFrame,
    rebalance_freq: int = 21,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rebalance to equal weights every `rebalance_freq` trading days.

    Returns
    -------
    returns        : (T-1,) daily portfolio returns
    weights_history: (T-1, N) weights at each step
    """
    N = prices.shape[1]
    eq_w = np.ones(N) / N
    simple_returns = prices.pct_change().dropna().values

    T = len(simple_returns)
    weights = np.zeros((T, N))
    current_w = eq_w.copy()

    for t in range(T):
        if t % rebalance_freq == 0:
            current_w = eq_w.copy()
        weights[t] = current_w
        # drift weights
        growth = 1 + simple_returns[t]
        current_w = current_w * growth
        s = current_w.sum()
        if s > 0:
            current_w /= s

    port_returns = (weights * simple_returns).sum(axis=1)
    return port_returns, weights


def mean_variance_baseline(
    prices: pd.DataFrame,
    train_end: str,
    rebalance_freq: int = 21,
    shrinkage: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Mean-variance optimisation with Ledoit-Wolf-style diagonal shrinkage.
    Refit once using training data; apply fixed weights over eval period.
    """
    N = prices.shape[1]
    train_prices = prices.loc[:train_end]
    train_rets = np.log(train_prices / train_prices.shift(1)).dropna()

    mu = train_rets.mean().values
    Sigma = train_rets.cov().values
    Sigma = (1 - shrinkage) * Sigma + shrinkage * np.diag(np.diag(Sigma))

    def neg_sharpe(w):
        r = w @ mu
        v = np.sqrt(w @ Sigma @ w + 1e-10)
        return -r / v

    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    bounds = [(0.01, 0.99)] * N
    w0 = np.ones(N) / N
    res = minimize(neg_sharpe, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    mv_w = res.x if res.success else w0

    eval_prices = prices.loc[train_end:]
    simple_returns = eval_prices.pct_change().dropna().values
    T = len(simple_returns)

    weights = np.zeros((T, N))
    current_w = mv_w.copy()

    for t in range(T):
        if t % rebalance_freq == 0:
            current_w = mv_w.copy()
        weights[t] = current_w
        growth = 1 + simple_returns[t]
        current_w = current_w * growth
        s = current_w.sum()
        if s > 0:
            current_w /= s

    port_returns = (weights * simple_returns).sum(axis=1)
    return port_returns, weights


def buy_and_hold_baseline(
    prices: pd.DataFrame,
    start_weights: np.ndarray = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Buy-and-hold from initial equal weights, no rebalancing."""
    N = prices.shape[1]
    if start_weights is None:
        start_weights = np.ones(N) / N

    simple_returns = prices.pct_change().dropna().values
    T = len(simple_returns)

    weights = np.zeros((T, N))
    current_w = start_weights.copy()

    for t in range(T):
        weights[t] = current_w
        growth = 1 + simple_returns[t]
        current_w = current_w * growth
        s = current_w.sum()
        if s > 0:
            current_w /= s

    port_returns = (weights * simple_returns).sum(axis=1)
    return port_returns, weights
