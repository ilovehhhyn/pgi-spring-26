"""Run trained policy on held-out test period and compare to baselines."""

import os
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import SAC, PPO

from env.portfolio_env import PortfolioEnv
from backtest.metrics import compute_metrics
from backtest.baselines import equal_weight_baseline, mean_variance_baseline, buy_and_hold_baseline
from train.train_sac import build_state_matrix


def run_policy_backtest(
    model,
    state_matrix: np.ndarray,
    returns: np.ndarray,
    lambda_risk: float,
    kappa_turnover: float,
    action_smooth: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Roll the trained policy deterministically over the full state matrix."""
    N = returns.shape[1]
    T = len(state_matrix)

    env = PortfolioEnv(
        state_matrix=state_matrix,
        returns=returns,
        episode_len=T - 1,
        lambda_risk=lambda_risk,
        kappa_turnover=kappa_turnover,
        reward_mode="full",
        action_smooth=action_smooth,
    )

    obs, _ = env.reset()
    # force episode to start at index 0 (no random start for backtest)
    env._start_idx = 0
    obs = env._get_obs()

    all_returns = []
    all_weights = []

    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        all_returns.append(info["raw_return"])
        all_weights.append(info["weights"].copy())
        done = terminated or truncated

    return np.array(all_returns), np.array(all_weights)


def backtest(
    model_path: str,
    cfg_path: str = None,
    algorithm: str = "SAC",
    cost_bps: float = 10.0,
    output_dir: str = None,
):
    if cfg_path is None:
        cfg_path = os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    if algorithm == "SAC":
        model = SAC.load(model_path)
    else:
        model = PPO.load(model_path)

    state_matrix, returns = build_state_matrix(cfg, split="test")
    rl_returns, rl_weights = run_policy_backtest(
        model, state_matrix, returns,
        cfg["lambda_risk"], cfg["kappa_turnover"],
        action_smooth=cfg.get("action_smooth", 0.15),
    )

    processed = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
    prices = pd.read_csv(os.path.join(processed, "prices.csv"), index_col=0, parse_dates=True)
    test_prices = prices.loc[cfg["test_start"]:cfg["test_end"]]

    ew_returns, ew_weights = equal_weight_baseline(test_prices)
    mv_returns, mv_weights = mean_variance_baseline(prices, cfg["train_end"])
    bh_returns, bh_weights = buy_and_hold_baseline(test_prices)

    results = {}
    for name, rets, weights in [
        ("RL", rl_returns, rl_weights),
        ("EqualWeight", ew_returns, ew_weights),
        ("MeanVariance", mv_returns, mv_weights),
        ("BuyAndHold", bh_returns, bh_weights),
    ]:
        results[name] = compute_metrics(rets, weights, cost_bps=cost_bps)

    print("\n=== Backtest Results ===")
    print(f"{'Strategy':<15} {'NetSharpe':>10} {'GrossSharpe':>12} {'MaxDD':>8} {'Turnover':>10} {'NetReturn':>10}")
    for name, m in results.items():
        print(
            f"{name:<15} {m['net_sharpe']:>10.3f} {m['gross_sharpe']:>12.3f} "
            f"{m['max_drawdown']:>8.3f} {m['annual_turnover']:>10.2f} "
            f"{m['net_annualized_return']:>10.3f}"
        )

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        _plot_equity_curves(
            {"RL": rl_returns, "EqualWeight": ew_returns,
             "MeanVariance": mv_returns, "BuyAndHold": bh_returns},
            os.path.join(output_dir, "equity_curves.png"),
        )
        _plot_weight_allocation(rl_weights, cfg["assets"],
                                os.path.join(output_dir, "weight_allocation.png"))

    return results


def _plot_equity_curves(returns_dict: dict, save_path: str):
    plt.figure(figsize=(12, 6))
    for name, rets in returns_dict.items():
        cum = np.cumprod(1 + rets)
        plt.plot(cum, label=name)
    plt.title("Equity Curves (net of costs)")
    plt.xlabel("Trading Day")
    plt.ylabel("Portfolio Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def _plot_weight_allocation(weights: np.ndarray, assets: list, save_path: str):
    plt.figure(figsize=(12, 4))
    plt.stackplot(range(len(weights)), weights.T, labels=assets, alpha=0.8)
    plt.title("RL Agent Weight Allocation Over Time")
    plt.xlabel("Trading Day")
    plt.ylabel("Weight")
    plt.legend(loc="upper left", fontsize=7)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--algorithm", default="SAC")
    parser.add_argument("--output_dir", default="results/")
    args = parser.parse_args()
    backtest(args.model, algorithm=args.algorithm, output_dir=args.output_dir)
