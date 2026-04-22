"""SAC training entry point."""

import os
import yaml
import numpy as np
import pandas as pd
from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from env.portfolio_env import PortfolioEnv
from train.callbacks import PortfolioLogCallback
from features.rolling import compute_rolling_features
from features.kalman import fit_kf_trend, normalize_kf_features, save_kf_params
from features.macro import compute_macro_features


def build_state_matrix(cfg: dict, split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    processed = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
    # Load FULL price history — normalization stats must be computed on training period
    # regardless of which split we're building features for.
    prices_full = pd.read_csv(os.path.join(processed, "prices.csv"), index_col=0, parse_dates=True)
    vix = pd.read_csv(os.path.join(processed, "vix.csv"), index_col=0, parse_dates=True).squeeze()
    spread = pd.read_csv(os.path.join(processed, "yield_spread.csv"), index_col=0, parse_dates=True).squeeze()

    log_prices_full = np.log(prices_full)

    # Rolling features on full history; train_end anchors z-score stats
    roll_feats, roll_idx, _ = compute_rolling_features(
        prices_full, windows=cfg["rolling_windows"],
        vol_window=cfg["vol_window"], train_end=cfg["train_end"]
    )

    kf_params_path = os.path.join(processed, "kf_params.pkl")
    if split == "train" or not os.path.exists(kf_params_path):
        kf_raw, kf_params = fit_kf_trend(log_prices_full, cfg["train_end"], cfg["kf_em_iterations"])
        save_kf_params(kf_params, kf_params_path)
    else:
        from features.kalman import apply_kf_trend, load_kf_params
        kf_params = load_kf_params(kf_params_path)
        kf_raw = apply_kf_trend(log_prices_full, kf_params)

    train_end_idx = (prices_full.index <= cfg["train_end"]).sum() - 1
    kf_norm, _ = normalize_kf_features(kf_raw, train_end_idx)
    kf_flat = kf_norm.reshape(len(prices_full), -1)

    macro_arr, _ = compute_macro_features(vix, spread, prices_full.index, cfg["train_end"])

    # Align kf and macro to roll_idx (rolling drops leading NaN rows)
    full_idx = prices_full.index
    roll_mask = full_idx.isin(roll_idx)
    kf_aligned = kf_flat[roll_mask]
    macro_aligned = macro_arr[roll_mask]

    min_len = min(len(roll_feats), len(kf_aligned), len(macro_aligned))
    state_full = np.concatenate([
        roll_feats[-min_len:],
        kf_aligned[-min_len:],
        macro_aligned[-min_len:],
    ], axis=1).astype(np.float32)
    state_full_idx = roll_idx[-min_len:]

    # Slice to the requested split period
    split_ranges = {
        "train": (cfg["train_start"], cfg["train_end"]),
        "val":   (cfg["val_start"],   cfg["val_end"]),
        "test":  (cfg["test_start"],  cfg["test_end"]),
    }
    start, end = split_ranges[split]
    period_mask = (state_full_idx >= start) & (state_full_idx <= end)
    state = state_full[period_mask]
    period_idx = state_full_idx[period_mask]

    # Returns aligned to the same period (one extra row before for diff)
    first_loc = prices_full.index.get_loc(period_idx[0])
    prices_slice = prices_full.iloc[first_loc: first_loc + len(state) + 1]
    log_returns = np.diff(np.log(prices_slice.values), axis=0).astype(np.float32)
    simple_returns = (np.exp(log_returns) - 1).astype(np.float32)

    min_len2 = min(len(state), len(simple_returns))
    return state[:min_len2], simple_returns[:min_len2]


def train(cfg_path: str = None, seed: int = 42):
    if cfg_path is None:
        cfg_path = os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    state_matrix, returns = build_state_matrix(cfg, split="train")

    env = PortfolioEnv(
        state_matrix=state_matrix,
        returns=returns,
        episode_len=252,
        lambda_risk=cfg["lambda_risk"],
        kappa_turnover=cfg["kappa_turnover"],
        reward_mode="full",
        action_smooth=cfg.get("action_smooth", 0.15),
        seed=seed,
    )
    check_env(env, warn=True)
    env = Monitor(env)

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=cfg["learning_rate"],
        buffer_size=cfg["buffer_size"],
        batch_size=cfg["batch_size"],
        tau=cfg["tau"],
        gamma=cfg["gamma"],
        train_freq=cfg["train_freq"],
        gradient_steps=cfg["gradient_steps"],
        verbose=1,
        seed=seed,
    )

    checkpoint_dir = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    from stable_baselines3.common.callbacks import CheckpointCallback
    callbacks = [
        PortfolioLogCallback(),
        CheckpointCallback(
            save_freq=50_000,
            save_path=checkpoint_dir,
            name_prefix="sac_portfolio",
        ),
    ]

    model.learn(total_timesteps=cfg["total_timesteps"], callback=callbacks)
    model.save(os.path.join(checkpoint_dir, "sac_portfolio_final"))
    print("Training complete. Model saved.")
    return model


if __name__ == "__main__":
    train()
