"""Rolling return and realized volatility features."""

import numpy as np
import pandas as pd


def compute_rolling_features(
    prices: pd.DataFrame,
    windows: list[int] = [1, 5, 20],
    vol_window: int = 20,
    train_end: str = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Compute rolling returns and realized vol, z-score normalized using train stats.

    Returns
    -------
    features : np.ndarray of shape (T, N * (len(windows) + 1))
    feature_names : list of str
    """
    log_returns = np.log(prices / prices.shift(1))

    feature_frames = []
    feature_names = []

    for w in windows:
        ret = log_returns.rolling(w).sum()
        feature_frames.append(ret)
        feature_names += [f"ret_{w}d_{a}" for a in prices.columns]

    realized_vol = log_returns.rolling(vol_window).std() * np.sqrt(252)
    feature_frames.append(realized_vol)
    feature_names += [f"rvol_20d_{a}" for a in prices.columns]

    combined = pd.concat(feature_frames, axis=1)
    combined.columns = feature_names
    combined = combined.dropna()

    if train_end is not None:
        train_mask = combined.index <= train_end
        mu = combined[train_mask].mean()
        sigma = combined[train_mask].std().replace(0, 1)
    else:
        mu = combined.mean()
        sigma = combined.std().replace(0, 1)

    normalized = (combined - mu) / sigma

    return normalized.values.astype(np.float32), normalized.index, feature_names
