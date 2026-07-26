"""Macro feature preprocessing: VIX and yield curve slope."""

import numpy as np
import pandas as pd


def compute_macro_features(
    vix: pd.Series,
    yield_spread: pd.Series,
    index: pd.DatetimeIndex,
    train_end: str,
) -> tuple[np.ndarray, list[str]]:
    """
    Align VIX and yield spread to the given index, z-score normalize on train period.

    Returns
    -------
    macro_arr  : np.ndarray of shape (T, 2)
    feat_names : list of str
    """
    macro = pd.DataFrame({"VIX": vix, "yield_spread": yield_spread})
    macro = macro.reindex(index).ffill().bfill()

    train_mask = macro.index <= train_end
    mu = macro[train_mask].mean()
    sigma = macro[train_mask].std().replace(0, 1)

    normalized = (macro - mu) / sigma
    return normalized.values.astype(np.float32), list(macro.columns)
