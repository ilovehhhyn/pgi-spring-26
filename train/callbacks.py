"""Custom SB3 callbacks for logging and early stopping."""

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback


class PortfolioLogCallback(BaseCallback):
    """Log episode-level Sharpe, turnover, and entropy coefficient."""

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self._episode_rewards: list[float] = []
        self._episode_turnovers: list[float] = []
        self._current_ep_reward = 0.0
        self._current_ep_turnover = 0.0

    def _on_step(self) -> bool:
        reward = self.locals["rewards"][0]
        info = self.locals["infos"][0]

        self._current_ep_reward += reward
        self._current_ep_turnover += info.get("turnover", 0.0)

        done = self.locals["dones"][0]
        if done:
            self._episode_rewards.append(self._current_ep_reward)
            self._episode_turnovers.append(self._current_ep_turnover)
            self._current_ep_reward = 0.0
            self._current_ep_turnover = 0.0

            if len(self._episode_rewards) >= 10:
                recent_rewards = self._episode_rewards[-10:]
                sharpe_proxy = (
                    np.mean(recent_rewards) / (np.std(recent_rewards) + 1e-8)
                )
                mean_turnover = np.mean(self._episode_turnovers[-10:])
                self.logger.record("portfolio/episode_sharpe_proxy", sharpe_proxy)
                self.logger.record("portfolio/mean_turnover", mean_turnover)

            # log SAC entropy coefficient if available
            if hasattr(self.model, "ent_coef_tensor"):
                import torch
                ent_coef = float(self.model.ent_coef_tensor.item()
                                 if hasattr(self.model.ent_coef_tensor, "item")
                                 else self.model.ent_coef_tensor)
                self.logger.record("portfolio/ent_coef", ent_coef)

        return True
