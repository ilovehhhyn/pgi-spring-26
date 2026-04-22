"""Gymnasium portfolio environment for RL-based rebalancing."""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from rewards.reward import compute_reward, compute_return_only_reward


class PortfolioEnv(gym.Env):
    """
    Single-episode environment over a contiguous window of trading days.

    Parameters
    ----------
    state_matrix  : np.ndarray (T, state_dim)  — pre-built, normalised feature matrix
    returns       : np.ndarray (T, N)           — daily simple returns per asset
    episode_len   : int  — trading days per episode (default 252)
    lambda_risk   : float
    kappa_turnover: float
    reward_mode   : 'full' | 'return_only'
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        state_matrix: np.ndarray,
        returns: np.ndarray,
        episode_len: int = 252,
        lambda_risk: float = 0.1,
        kappa_turnover: float = 0.002,
        reward_mode: str = "full",
        action_smooth: float = 0.15,
        seed: int = None,
    ):
        super().__init__()

        assert state_matrix.shape[0] == returns.shape[0], "state and returns must have same T"
        assert episode_len <= state_matrix.shape[0], "episode_len exceeds data length"

        self.state_matrix = state_matrix.astype(np.float32)
        self.returns = returns.astype(np.float32)
        self.episode_len = episode_len
        self.lambda_risk = lambda_risk
        self.kappa_turnover = kappa_turnover
        self.reward_mode = reward_mode
        self.action_smooth = action_smooth

        self.T, self.state_dim = state_matrix.shape
        self.N = returns.shape[1]

        # Action: target weights in [0, 1]^N; softmax applied inside step()
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.N,), dtype=np.float32
        )
        # Observation: state features + current weights + drawdown scalar
        obs_dim = self.state_dim + self.N + 1
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self._rng = np.random.default_rng(seed)
        self._start_idx = 0
        self._step_idx = 0
        self._weights = np.ones(self.N, dtype=np.float32) / self.N
        self._portfolio_value = 1.0
        self._peak_value = 1.0

    # ------------------------------------------------------------------
    def _softmax_weights(self, action: np.ndarray) -> np.ndarray:
        a = action - action.max()
        w = np.exp(a)
        w /= w.sum()
        w = np.clip(w, 0.01, 0.99)
        w /= w.sum()
        return w.astype(np.float32)

    def _get_obs(self) -> np.ndarray:
        state = self.state_matrix[self._start_idx + self._step_idx]
        drawdown = np.array(
            [(self._portfolio_value - self._peak_value) / (self._peak_value + 1e-8)],
            dtype=np.float32,
        )
        return np.concatenate([state, self._weights, drawdown])

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        max_start = self.T - self.episode_len - 1
        self._start_idx = int(self._rng.integers(0, max(1, max_start)))
        self._step_idx = 0
        self._weights = np.ones(self.N, dtype=np.float32) / self.N
        self._portfolio_value = 1.0
        self._peak_value = 1.0
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        target = self._softmax_weights(action)
        # Blend toward target — caps per-step turnover structurally
        new_weights = self.action_smooth * target + (1.0 - self.action_smooth) * self._weights
        new_weights = new_weights / new_weights.sum()
        turnover = float(np.abs(new_weights - self._weights).sum())
        self._weights = new_weights

        t = self._start_idx + self._step_idx
        asset_returns = self.returns[t]
        portfolio_return = float(np.dot(self._weights, asset_returns))

        # rolling 20-step realised vol (annualised)
        vol_window = min(20, self._step_idx + 1)
        start_v = max(0, self._step_idx + 1 - vol_window)
        past_rets = self.returns[self._start_idx + start_v: t + 1]
        port_past = past_rets @ self._weights
        portfolio_vol = float(np.std(port_past) * np.sqrt(252)) if len(port_past) > 1 else 0.0

        if self.reward_mode == "full":
            reward = compute_reward(
                portfolio_return, portfolio_vol, turnover,
                self.lambda_risk, self.kappa_turnover,
            )
        else:
            reward = compute_return_only_reward(portfolio_return)

        self._portfolio_value *= (1.0 + portfolio_return)
        self._peak_value = max(self._peak_value, self._portfolio_value)

        self._step_idx += 1
        terminated = self._step_idx >= self.episode_len
        truncated = False

        info = {
            "portfolio_value": self._portfolio_value,
            "weights": self._weights.copy(),
            "turnover": turnover,
            "raw_return": portfolio_return,
            "portfolio_vol": portfolio_vol,
        }

        return self._get_obs(), reward, terminated, truncated, info
