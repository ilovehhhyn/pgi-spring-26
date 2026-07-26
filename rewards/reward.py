"""Portfolio reward function."""

import numpy as np


def compute_reward(
    log_return: float,
    portfolio_vol: float,
    turnover: float,
    lambda_risk: float = 0.1,
    kappa_turnover: float = 0.002,
) -> float:
    """
    r = log(1 + r_p) - lambda * sigma - kappa * ||w_t - w_{t-1}||_1

    Reward is scaled by 100 (expressed in percentage terms) for healthy gradients.
    log_return and portfolio_vol should be on a per-step (daily) basis.
    """
    reward = np.log1p(log_return) - lambda_risk * portfolio_vol - kappa_turnover * turnover
    return float(reward * 100)


def compute_return_only_reward(log_return: float) -> float:
    return float(np.log1p(log_return) * 100)
