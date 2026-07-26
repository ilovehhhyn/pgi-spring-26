"""Orchestrate ablation experiments across config variants."""

import os
import yaml
import copy
import numpy as np
import pandas as pd
from stable_baselines3 import SAC, PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from env.portfolio_env import PortfolioEnv
from train.callbacks import PortfolioLogCallback
from train.train_sac import build_state_matrix
from backtest.metrics import compute_metrics

ABLATION_CONFIGS_DIR = os.path.join(os.path.dirname(__file__), "configs")
BASE_CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")
SEED = 42


def build_ablation_state(base_cfg: dict, abl_cfg: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Build state matrix respecting ablation flags:
      - use_kf_features: bool
      - use_macro_features: bool
    """
    import pandas as pd
    from features.rolling import compute_rolling_features
    from features.kalman import (fit_kf_trend, apply_kf_trend,
                                  normalize_kf_features, save_kf_params, load_kf_params)
    from features.macro import compute_macro_features
    from features.rolling import compute_rolling_features

    processed = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
    prices = pd.read_csv(os.path.join(processed, "prices.csv"), index_col=0, parse_dates=True)
    vix = pd.read_csv(os.path.join(processed, "vix.csv"), index_col=0, parse_dates=True).squeeze()
    spread = pd.read_csv(os.path.join(processed, "yield_spread.csv"), index_col=0, parse_dates=True).squeeze()

    split_ranges = {
        "train": (base_cfg["train_start"], base_cfg["train_end"]),
        "val":   (base_cfg["val_start"],   base_cfg["val_end"]),
        "test":  (base_cfg["test_start"],  base_cfg["test_end"]),
    }
    start, end = split_ranges[split]
    prices = prices.loc[start:end]
    log_prices = np.log(prices)

    roll_feats, roll_idx, _ = compute_rolling_features(
        prices, windows=base_cfg["rolling_windows"],
        vol_window=base_cfg["vol_window"], train_end=base_cfg["train_end"]
    )

    parts = [roll_feats]
    min_len = len(roll_feats)

    use_kf = abl_cfg.get("use_kf_features", True)
    if use_kf:
        kf_params_path = os.path.join(processed, "kf_params.pkl")
        if split == "train":
            kf_raw, kf_params = fit_kf_trend(log_prices, base_cfg["train_end"],
                                              base_cfg["kf_em_iterations"])
            save_kf_params(kf_params, kf_params_path)
        else:
            kf_params = load_kf_params(kf_params_path)
            kf_raw = apply_kf_trend(log_prices, kf_params)
        train_end_idx = (prices.index <= base_cfg["train_end"]).sum() - 1
        kf_norm, _ = normalize_kf_features(kf_raw, train_end_idx)
        kf_flat = kf_norm.reshape(len(prices), -1)
        parts.append(kf_flat[-min_len:])
    else:
        # EWMA z-score as replacement (20d EMA trend)
        log_r = np.log(prices / prices.shift(1)).dropna()
        ewma = log_r.ewm(span=20).mean()
        ewma_std = log_r.ewm(span=20).std().replace(0, 1)
        zscore = ((ewma - ewma_std.mean()) / ewma_std).values[-min_len:].astype(np.float32)
        parts.append(zscore)

    use_macro = abl_cfg.get("use_macro_features", True)
    if use_macro:
        macro_arr, _ = compute_macro_features(vix, spread, prices.index, base_cfg["train_end"])
        parts.append(macro_arr[-min_len:])

    state = np.concatenate(parts, axis=1).astype(np.float32)
    log_returns = np.diff(np.log(prices.values[-(min_len + 1):]), axis=0).astype(np.float32)
    simple_returns = (np.exp(log_returns) - 1).astype(np.float32)
    return state, simple_returns


def run_single_ablation(name: str, abl_cfg: dict, base_cfg: dict) -> dict:
    print(f"\n--- Ablation: {name} ---")

    state_train, returns_train = build_ablation_state(base_cfg, abl_cfg, "train")
    state_val, returns_val = build_ablation_state(base_cfg, abl_cfg, "val")

    reward_mode = abl_cfg.get("reward_mode", "full")
    env = PortfolioEnv(
        state_matrix=state_train, returns=returns_train, episode_len=252,
        lambda_risk=base_cfg["lambda_risk"], kappa_turnover=base_cfg["kappa_turnover"],
        reward_mode=reward_mode, seed=SEED,
    )
    env = Monitor(env)

    algorithm = abl_cfg.get("algorithm", "SAC")
    if algorithm == "SAC":
        model = SAC("MlpPolicy", env, learning_rate=base_cfg["learning_rate"],
                    buffer_size=base_cfg["buffer_size"], batch_size=base_cfg["batch_size"],
                    tau=base_cfg["tau"], gamma=base_cfg["gamma"], verbose=0, seed=SEED)
    else:
        model = PPO("MlpPolicy", env, n_steps=base_cfg["ppo_n_steps"],
                    batch_size=base_cfg["ppo_batch_size"], n_epochs=base_cfg["ppo_n_epochs"],
                    learning_rate=base_cfg["ppo_learning_rate"], verbose=0, seed=SEED)

    model.learn(total_timesteps=base_cfg["total_timesteps"], callback=PortfolioLogCallback())

    # evaluate on validation set
    N = returns_val.shape[1]
    T_val = len(state_val)
    val_env = PortfolioEnv(state_val, returns_val, episode_len=T_val - 1,
                           lambda_risk=base_cfg["lambda_risk"],
                           kappa_turnover=base_cfg["kappa_turnover"],
                           reward_mode=reward_mode)
    obs, _ = val_env.reset()
    val_env._start_idx = 0
    obs = val_env._get_obs()

    val_rets, val_wts = [], []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = val_env.step(action)
        val_rets.append(info["raw_return"])
        val_wts.append(info["weights"].copy())
        done = terminated or truncated

    metrics = compute_metrics(np.array(val_rets), np.array(val_wts),
                              cost_bps=base_cfg["cost_per_trade_bps"])
    metrics["name"] = name
    print(f"  Val net Sharpe: {metrics['net_sharpe']:.3f}")
    return metrics


def run_all_ablations():
    with open(BASE_CFG_PATH) as f:
        base_cfg = yaml.safe_load(f)

    ablation_files = sorted(
        f for f in os.listdir(ABLATION_CONFIGS_DIR) if f.endswith(".yaml")
    )

    all_results = []
    for fname in ablation_files:
        name = fname.replace(".yaml", "")
        with open(os.path.join(ABLATION_CONFIGS_DIR, fname)) as f:
            abl_cfg = yaml.safe_load(f)
        result = run_single_ablation(name, abl_cfg, base_cfg)
        all_results.append(result)

    df = pd.DataFrame(all_results).set_index("name")
    print("\n=== Ablation Summary ===")
    print(df[["net_sharpe", "gross_sharpe", "max_drawdown", "annual_turnover"]].to_string())

    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "ablation_summary.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path)
    print(f"\nSaved to {out_path}")
    return df


if __name__ == "__main__":
    run_all_ablations()
