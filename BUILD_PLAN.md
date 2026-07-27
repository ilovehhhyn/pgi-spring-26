# Build Plan

Step-by-step implementation plan for the RL portfolio rebalancing project. See [README.md](README.md) for the MDP formulation, algorithms, hyperparameters, and success criteria.

---

## Step 1 — Data Pipeline (`data/`)

- [ ] Implement `data/download.py` to fetch OHLCV data for 10 assets via `yfinance`
- [ ] Choose asset universe: e.g., SPY, QQQ, IEF, GLD, EFA, EEM, VNQ, LQD, SHY, DBC (diversified across equity/bond/commodity/real estate)
- [ ] Fetch VIX (^VIX) and 10Y–2Y yield spread from FRED or yfinance
- [ ] Define train/validation/test splits (e.g., 2010–2018 train, 2019–2020 val, 2021–2024 test)
- [ ] Save processed DataFrames to `data/processed/`

## Step 2 — Feature Engineering (`features/`)

- [ ] `rolling.py`: implement rolling returns (1d/5d/20d), realized vol (20d annualized), all normalized
- [ ] `kalman.py`: implement `fit_kf_trend(prices)` — fit KF via EM on training data, run `kf.filter()`, extract trend and uncertainty series
  - Fit `Q`, `R` per asset on training period only
  - Save fitted KF parameters; apply to val/test without re-fitting
  - Output shape: `(T, N, 2)` — trend and uncertainty per asset per timestep
- [ ] `macro.py`: fetch and normalize VIX and yield curve slope
- [ ] Assemble full state matrix: `(T, state_dim)` combining all features
- [ ] Run `tests/test_kalman.py` — verify output shapes, check trend series is smoother than raw EWMA

## Step 3 — Gymnasium Environment (`env/portfolio_env.py`)

- [ ] Subclass `gymnasium.Env`
- [ ] Define `observation_space`: `Box(low=-np.inf, high=np.inf, shape=(state_dim,))`
- [ ] Define `action_space`: `Box(low=0, high=1, shape=(N,))` — softmax applied inside `step()`
- [ ] Implement `reset()`: return initial state at episode start, reset weight vector to equal-weight
- [ ] Implement `step(action)`:
  - Apply softmax to action → target weights
  - Compute portfolio return: `rₚₜ = (wₜ · rₜ)`
  - Compute reward (see reward.py)
  - Advance state index
  - Return `(next_obs, reward, terminated, truncated, info)`
- [ ] Include `info` dict with: portfolio value, current weights, turnover, raw return
- [ ] Run `tests/test_env.py`: gym `check_env()`, verify episode rollout, inspect reward range

## Step 4 — Reward Function (`rewards/reward.py`)

- [ ] Implement `compute_reward(log_return, portfolio_vol, turnover, lambda_, kappa)`
- [ ] Initialize `λ=0.1`, `κ=0.002` as starting values
- [ ] Run `tests/test_reward.py` — verify sign, scale, edge cases (zero turnover, max drawdown)
- [ ] Tune `λ` and `κ` on validation Sharpe after initial training runs

## Step 5 — Training (`train/`)

- [ ] `train_sac.py`:
  - Instantiate `portfolio_env.py`
  - Configure SAC: `learning_rate=3e-4`, `buffer_size=100_000`, `batch_size=256`, `tau=0.005`, `gamma=0.99`
  - Add custom callback (`callbacks.py`) logging: episode Sharpe, turnover rate, entropy coefficient
  - Train for 500k–1M steps; checkpoint every 50k steps
- [ ] `train_ppo.py`: PPO fallback with `n_steps=2048`, `batch_size=64`, `n_epochs=10`
- [ ] Monitor: episode reward curve, Sharpe on val set, turnover rate (flag if >2x baseline)

## Step 6 — Backtest (`backtest/`)

- [ ] `baselines.py`: implement equal-weight, mean-variance (with shrinkage), buy-and-hold
- [ ] `backtest.py`: run trained policy on held-out test period; record daily weights, returns, trades
- [ ] `metrics.py`: compute annualized Sharpe, max drawdown, annualized turnover, net-of-cost return (assume 10bps per trade)
- [ ] Generate equity curve and weight allocation plots

## Step 7 — Ablations (`ablations/`)

Run all combinations of:

| Ablation | Variable |
|---|---|
| KF state vs. EWMA state | State features |
| With macro vs. without macro features | State features |
| Full reward vs. return-only reward | Reward function |
| SAC vs. PPO | Algorithm |

- [ ] `run_ablations.py`: loop over `configs/ablations/*.yaml`, train each, record val Sharpe
- [ ] Produce ablation summary table comparing all variants

---

## Implementation Notes for Coding Agent

1. **KF fitting is train-only.** Fit `Q` and `R` via EM exclusively on the training period. Serialize fitted KF params (e.g., with `pickle` or `numpy.save`) and load for val/test inference. Never re-fit on val/test data.

2. **Normalize after KF, not before.** Run KF on raw log prices. Normalize the output trend and uncertainty series using training-period mean/std before concatenating into the state vector.

3. **Episode structure.** Each training episode is a rolling window of ~252 trading days (1 year). Episodes are sampled randomly from the training period. This prevents the agent from memorizing a single trajectory and improves generalization.

4. **Action clipping.** After softmax, clip weights to `[0.01, 0.99]` per asset to avoid degenerate all-or-nothing allocations during early training.

5. **Reward scaling.** Daily log returns are on the order of 1e-3. Scale the reward by 100 (i.e., express in percentage terms) before passing to the agent to keep gradients healthy.

6. **Baseline comparison is net-of-cost.** Apply the same 10bps-per-trade friction to all baselines during backtest. Equal-weight rebalanced monthly and mean-variance rebalanced monthly are the primary comparisons.

7. **Ablation discipline.** Each ablation variant should use the same random seed, same train/val/test splits, and same total training steps. Only change the variable under study.

8. **Check env first.** Before any training run, call `stable_baselines3.common.env_checker.check_env(env)` to validate the gymnasium environment. Fix all warnings before proceeding.
