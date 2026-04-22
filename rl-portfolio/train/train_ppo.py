"""PPO training entry point (fallback)."""

import os
import yaml
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from env.portfolio_env import PortfolioEnv
from train.callbacks import PortfolioLogCallback
from train.train_sac import build_state_matrix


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
        seed=seed,
    )
    check_env(env, warn=True)
    env = Monitor(env)

    model = PPO(
        "MlpPolicy",
        env,
        n_steps=cfg["ppo_n_steps"],
        batch_size=cfg["ppo_batch_size"],
        n_epochs=cfg["ppo_n_epochs"],
        learning_rate=cfg["ppo_learning_rate"],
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
            name_prefix="ppo_portfolio",
        ),
    ]

    model.learn(total_timesteps=cfg["total_timesteps"], callback=callbacks)
    model.save(os.path.join(checkpoint_dir, "ppo_portfolio_final"))
    print("PPO training complete. Model saved.")
    return model


if __name__ == "__main__":
    train()
