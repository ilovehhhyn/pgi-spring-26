"""Kalman filter trend + uncertainty estimation per asset."""

import pickle
import numpy as np
import pandas as pd
from pykalman import KalmanFilter


def fit_kf_trend(
    log_prices: pd.DataFrame,
    train_end: str,
    n_em_iter: int = 10,
) -> tuple[np.ndarray, dict]:
    """
    Fit one KF per asset on training data via EM, then filter the full series.

    State: [level, trend]^T  (local linear trend model)
    Observation: log price (scalar)

    Parameters
    ----------
    log_prices : pd.DataFrame, shape (T, N)
    train_end  : last date of training period (inclusive)
    n_em_iter  : EM iterations for Q and R estimation

    Returns
    -------
    kf_features : np.ndarray of shape (T, N, 2)  — [trend_estimate, trend_uncertainty]
    kf_params   : dict  — serialisable fitted params per asset
    """
    F = np.array([[1.0, 1.0],
                  [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])

    train_mask = log_prices.index <= train_end
    T = len(log_prices)
    N = log_prices.shape[1]

    kf_features = np.zeros((T, N, 2), dtype=np.float32)
    kf_params = {}

    for i, asset in enumerate(log_prices.columns):
        series = log_prices[asset].values.astype(np.float64)
        train_series = series[train_mask]

        kf = KalmanFilter(
            transition_matrices=F,
            observation_matrices=H,
            n_dim_state=2,
            n_dim_obs=1,
        )
        kf = kf.em(train_series.reshape(-1, 1), n_iter=n_em_iter)

        state_means, state_covs = kf.filter(series.reshape(-1, 1))

        kf_features[:, i, 0] = state_means[:, 1].astype(np.float32)
        kf_features[:, i, 1] = state_covs[:, 1, 1].astype(np.float32)

        kf_params[asset] = {
            "transition_covariance": kf.transition_covariance,
            "observation_covariance": kf.observation_covariance,
            "initial_state_mean": kf.initial_state_mean,
            "initial_state_covariance": kf.initial_state_covariance,
        }

    return kf_features, kf_params


def apply_kf_trend(
    log_prices: pd.DataFrame,
    kf_params: dict,
) -> np.ndarray:
    """Apply previously fitted KF params to a new price series (val/test)."""
    F = np.array([[1.0, 1.0],
                  [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])

    T = len(log_prices)
    N = log_prices.shape[1]
    kf_features = np.zeros((T, N, 2), dtype=np.float32)

    for i, asset in enumerate(log_prices.columns):
        series = log_prices[asset].values.astype(np.float64)
        p = kf_params[asset]

        kf = KalmanFilter(
            transition_matrices=F,
            observation_matrices=H,
            transition_covariance=p["transition_covariance"],
            observation_covariance=p["observation_covariance"],
            initial_state_mean=p["initial_state_mean"],
            initial_state_covariance=p["initial_state_covariance"],
            n_dim_state=2,
            n_dim_obs=1,
        )
        state_means, state_covs = kf.filter(series.reshape(-1, 1))
        kf_features[:, i, 0] = state_means[:, 1].astype(np.float32)
        kf_features[:, i, 1] = state_covs[:, 1, 1].astype(np.float32)

    return kf_features


def normalize_kf_features(
    kf_features: np.ndarray,
    train_end_idx: int,
) -> tuple[np.ndarray, dict]:
    """
    Z-score normalize KF trend and uncertainty using train-period stats.

    Parameters
    ----------
    kf_features   : (T, N, 2)
    train_end_idx : integer index of last training timestep

    Returns
    -------
    normalized : (T, N, 2)
    stats      : dict with 'mean' and 'std' arrays of shape (N, 2)
    """
    train_data = kf_features[:train_end_idx + 1]
    mu = train_data.mean(axis=0)
    sigma = train_data.std(axis=0)
    sigma[sigma == 0] = 1.0

    normalized = (kf_features - mu) / sigma
    return normalized.astype(np.float32), {"mean": mu, "std": sigma}


def save_kf_params(kf_params: dict, path: str):
    with open(path, "wb") as f:
        pickle.dump(kf_params, f)


def load_kf_params(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)
