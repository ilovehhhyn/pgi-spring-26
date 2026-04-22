"""Backtest performance metrics."""

import numpy as np
import pandas as pd


def compute_metrics(
    returns: np.ndarray,
    weights_history: np.ndarray = None,
    cost_bps: float = 10.0,
) -> dict:
    """
    Parameters
    ----------
    returns         : daily portfolio simple returns (T,)
    weights_history : daily target weights (T, N), used for turnover
    cost_bps        : transaction cost per unit of turnover in basis points

    Returns
    -------
    dict with keys: sharpe, max_drawdown, annual_turnover, net_return, gross_return
    """
    returns = np.asarray(returns, dtype=np.float64)

    if weights_history is not None:
        weights_history = np.asarray(weights_history, dtype=np.float64)
        turnover = np.abs(np.diff(weights_history, axis=0)).sum(axis=1)
        daily_cost = turnover * cost_bps / 10_000
        net_returns = returns[1:] - daily_cost
    else:
        net_returns = returns
        turnover = np.zeros(len(returns))

    annual_factor = 252

    gross_sharpe = _sharpe(returns, annual_factor)
    net_sharpe = _sharpe(net_returns, annual_factor)

    cum = np.cumprod(1 + net_returns)
    max_dd = _max_drawdown(cum)

    annual_turnover = turnover.mean() * annual_factor if len(turnover) > 0 else 0.0
    net_annualized = (1 + net_returns).prod() ** (annual_factor / len(net_returns)) - 1
    gross_annualized = (1 + returns).prod() ** (annual_factor / len(returns)) - 1

    return {
        "gross_sharpe": gross_sharpe,
        "net_sharpe": net_sharpe,
        "max_drawdown": max_dd,
        "annual_turnover": annual_turnover,
        "net_annualized_return": net_annualized,
        "gross_annualized_return": gross_annualized,
    }


def _sharpe(returns: np.ndarray, annual_factor: int = 252) -> float:
    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)
    if sigma < 1e-10:
        return 0.0
    return float(mu / sigma * np.sqrt(annual_factor))


def _max_drawdown(cum_returns: np.ndarray) -> float:
    peak = np.maximum.accumulate(cum_returns)
    dd = (cum_returns - peak) / peak
    return float(dd.min())
