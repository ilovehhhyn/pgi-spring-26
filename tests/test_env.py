"""Gymnasium environment sanity checks."""

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from env.portfolio_env import PortfolioEnv


def _make_env(T=500, N=10, episode_len=252, reward_mode="full"):
    state_dim = 70
    state_matrix = np.random.randn(T, state_dim).astype(np.float32)
    returns = np.random.randn(T, N).astype(np.float32) * 0.01
    return PortfolioEnv(
        state_matrix=state_matrix,
        returns=returns,
        episode_len=episode_len,
        reward_mode=reward_mode,
        seed=0,
    )


def test_check_env():
    env = _make_env()
    check_env(env, warn=True)


def test_observation_space_shape():
    env = _make_env()
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape


def test_step_returns_correct_types():
    env = _make_env()
    obs, _ = env.reset()
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert obs.shape == env.observation_space.shape


def test_episode_terminates_at_correct_length():
    episode_len = 50
    env = _make_env(T=300, episode_len=episode_len)
    env.reset()
    steps = 0
    done = False
    while not done:
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        done = terminated or truncated
        steps += 1
    assert steps == episode_len


def test_weights_sum_to_one():
    env = _make_env()
    env.reset()
    for _ in range(10):
        _, _, terminated, _, info = env.step(env.action_space.sample())
        assert abs(info["weights"].sum() - 1.0) < 1e-5
        if terminated:
            break


def test_return_only_reward_mode():
    env = _make_env(reward_mode="return_only")
    check_env(env, warn=True)
    obs, _ = env.reset()
    _, reward, _, _, _ = env.step(env.action_space.sample())
    assert np.isfinite(reward)


def test_reward_range():
    env = _make_env()
    env.reset()
    rewards = []
    for _ in range(100):
        _, r, terminated, _, _ = env.step(env.action_space.sample())
        rewards.append(r)
        if terminated:
            env.reset()
    # rewards are scaled by 100; typical range is roughly [-5, 5]
    assert all(np.isfinite(r) for r in rewards)
