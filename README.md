# RL-Based Dynamic Portfolio Rebalancing with Kalman Filter State Estimation

## Project Overview

An RL agent (SAC/PPO) trained to make continuous, adaptive portfolio rebalancing decisions — replacing static rules with a learned policy that optimizes long-run risk-adjusted returns net of transaction costs. Kalman filter preprocessing replaces raw EWMA momentum features with cleaner trend estimates and uncertainty signals, giving the agent information that lookback windows cannot express.

**Target:** 15–30% net-of-cost Sharpe improvement vs. equal-weight and mean-variance baselines on held-out test data.

---

## Repo Structure

```
rl-portfolio/
│
├── data/
│   ├── raw/                        # Downloaded OHLCV CSVs (gitignored)
│   ├── processed/                  # Normalized feature arrays, KF outputs
│   └── download.py                 # yfinance/Alpaca fetcher script
│
├── features/
│   ├── __init__.py
│   ├── rolling.py                  # Rolling returns, realized vol computation
│   ├── kalman.py                   # KF trend + uncertainty estimation (core)
│   └── macro.py                    # VIX, yield curve slope fetchers
│
├── env/
│   ├── __init__.py
│   └── portfolio_env.py            # gymnasium.Env subclass: step(), reset(), spaces
│
├── rewards/
│   ├── __init__.py
│   └── reward.py                   # Reward function and tunable penalty params
│
├── train/
│   ├── __init__.py
│   ├── train_sac.py                # SAC training loop (stable-baselines3)
│   ├── train_ppo.py                # PPO fallback training loop
│   └── callbacks.py                # Custom SB3 callbacks: logging, early stopping
│
├── backtest/
│   ├── __init__.py
│   ├── backtest.py                 # Held-out test period evaluation
│   ├── baselines.py                # Equal-weight, mean-variance, buy-and-hold
│   └── metrics.py                  # Sharpe, drawdown, turnover, net-of-cost return
│
├── ablations/
│   ├── run_ablations.py            # Orchestrates all ablation experiments
│   └── configs/
│       ├── kf_state.yaml           # Full state with KF features
│       ├── ewma_state.yaml         # State with raw EWMA z-score (no KF)
│       ├── no_macro.yaml           # State without macro features
│       ├── reward_full.yaml        # Full reward (return + vol + turnover penalties)
│       └── reward_return_only.yaml # Reward with log return only
│
├── configs/
│   └── default.yaml                # All hyperparameters (see section below)
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_kf_feature_inspection.ipynb
│   ├── 03_training_curves.ipynb
│   └── 04_backtest_results.ipynb
│
├── tests/
│   ├── test_env.py                 # Gym env sanity checks (spaces, step, reset)
│   ├── test_kalman.py              # KF output shape and stationarity checks
│   └── test_reward.py             # Reward function unit tests
│
├── requirements.txt
├── README.md
└── PLAN.md                         # This file
```

---

## MDP Formulation

### State `sₜ`

Per-asset features (for N assets, ~70–85 total features for N=10):

| Feature | Source | Notes |
|---|---|---|
| Rolling return 1d | `rolling.py` | Per asset, normalized |
| Rolling return 5d | `rolling.py` | Per asset, normalized |
| Rolling return 20d | `rolling.py` | Per asset, normalized |
| Realized vol (20d) | `rolling.py` | Annualized, normalized |
| **KF trend estimate** | `kalman.py` | Replaces raw EWMA z-score |
| **KF trend uncertainty** | `kalman.py` | Posterior variance — new signal |
| Current weight vector | `portfolio_env.py` | wₜ ∈ [0,1]ᴺ |
| Portfolio drawdown from peak | `portfolio_env.py` | Scalar |
| VIX | `macro.py` | Normalized |
| Yield curve slope (10Y–2Y) | `macro.py` | Normalized |

All features are normalized (z-score or min-max) before entering the observation space. Normalization statistics are fit on the training period only and applied to validation/test.

### Action `aₜ`

Target weight vector `w ∈ [0,1]ᴺ` passed through softmax (long-only, fully invested). Prototype uses direct softmax output. Incremental delta formulation (`Δw ∈ [−ε, +ε]ᴺ`) is an optional extension.

### Reward `rₜ`

```
rₜ = log(1 + rₚₜ) − λ·σₜ − κ·‖wₜ − wₜ₋₁‖₁
```

- `log(1 + rₚₜ)`: log portfolio return at step t (temporally additive, naturally penalizes drawdowns)
- `λ·σₜ`: risk aversion penalty on realized portfolio vol; `σₜ` is KF-smoothed (see features/kalman.py)
- `κ·‖wₜ − wₜ₋₁‖₁`: L1 turnover penalty; directly penalizes unnecessary trading
- Hyperparameters `λ` and `κ` tuned on validation set

Dense reward at every step (not terminal Sharpe) for stable gradient signal.

---

## Key Algorithms

### Kalman Filter — Trend + Uncertainty Estimation (`features/kalman.py`)

Model each asset's log price as a local linear trend (level + velocity):

```
State vector:   xₜ = [level, trend]ᵀ

Transition:     xₜ = F·xₜ₋₁ + wₜ,    wₜ ~ N(0, Q)
                F = [[1, 1],
                     [0, 1]]

Observation:    yₜ = H·xₜ + vₜ,       vₜ ~ N(0, R)
                H = [[1, 0]]
```

- `Q` (process noise) and `R` (observation noise) fit via EM on training data using `pykalman`
- Output per asset per timestep:
  - `x̂ₜ|ₜ[1]` → **KF trend estimate** (cleaned velocity, replaces EWMA z-score)
  - `Pₜ|ₜ[1,1]` → **KF trend uncertainty** (posterior variance of trend)
- Pre-computed over full training window before gymnasium loop; no real-time update needed for backtesting

**Why this beats EWMA:** EWMA is a fixed exponential smoother — it cannot express uncertainty. The KF posterior covariance `P` tells the agent how confident the trend estimate is, enabling risk-sensitive behavior (reduce position when `P` is high, increase when `P` is low) that is structurally impossible with EWMA alone.

### RL Algorithm — SAC (Primary)

Soft Actor-Critic with entropy regularization. Chosen for:
- Sample efficiency (off-policy, replay buffer)
- Automatic entropy tuning (built-in exploration–exploitation balance)
- Stable performance on continuous action spaces

PPO is the fallback: on-policy, simpler to debug, directly applicable from prior coursework.

Both available via `stable-baselines3`.

---

## Build Plan

### Step 1 — Data Pipeline (`data/`)

- [ ] Implement `data/download.py` to fetch OHLCV data for 10 assets via `yfinance`
- [ ] Choose asset universe: e.g., SPY, QQQ, IEF, GLD, EFA, EEM, VNQ, LQD, SHY, DBC (diversified across equity/bond/commodity/real estate)
- [ ] Fetch VIX (^VIX) and 10Y–2Y yield spread from FRED or yfinance
- [ ] Define train/validation/test splits (e.g., 2010–2018 train, 2019–2020 val, 2021–2024 test)
- [ ] Save processed DataFrames to `data/processed/`

### Step 2 — Feature Engineering (`features/`)

- [ ] `rolling.py`: implement rolling returns (1d/5d/20d), realized vol (20d annualized), all normalized
- [ ] `kalman.py`: implement `fit_kf_trend(prices)` — fit KF via EM on training data, run `kf.filter()`, extract trend and uncertainty series
  - Fit `Q`, `R` per asset on training period only
  - Save fitted KF parameters; apply to val/test without re-fitting
  - Output shape: `(T, N, 2)` — trend and uncertainty per asset per timestep
- [ ] `macro.py`: fetch and normalize VIX and yield curve slope
- [ ] Assemble full state matrix: `(T, state_dim)` combining all features
- [ ] Run `tests/test_kalman.py` — verify output shapes, check trend series is smoother than raw EWMA

### Step 3 — Gymnasium Environment (`env/portfolio_env.py`)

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

### Step 4 — Reward Function (`rewards/reward.py`)

- [ ] Implement `compute_reward(log_return, portfolio_vol, turnover, lambda_, kappa)`
- [ ] Initialize `λ=0.1`, `κ=0.002` as starting values
- [ ] Run `tests/test_reward.py` — verify sign, scale, edge cases (zero turnover, max drawdown)
- [ ] Tune `λ` and `κ` on validation Sharpe after initial training runs

### Step 5 — Training (`train/`)

- [ ] `train_sac.py`:
  - Instantiate `portfolio_env.py`
  - Configure SAC: `learning_rate=3e-4`, `buffer_size=100_000`, `batch_size=256`, `tau=0.005`, `gamma=0.99`
  - Add custom callback (`callbacks.py`) logging: episode Sharpe, turnover rate, entropy coefficient
  - Train for 500k–1M steps; checkpoint every 50k steps
- [ ] `train_ppo.py`: PPO fallback with `n_steps=2048`, `batch_size=64`, `n_epochs=10`
- [ ] Monitor: episode reward curve, Sharpe on val set, turnover rate (flag if >2x baseline)

### Step 6 — Backtest (`backtest/`)

- [ ] `baselines.py`: implement equal-weight, mean-variance (with shrinkage), buy-and-hold
- [ ] `backtest.py`: run trained policy on held-out test period; record daily weights, returns, trades
- [ ] `metrics.py`: compute annualized Sharpe, max drawdown, annualized turnover, net-of-cost return (assume 10bps per trade)
- [ ] Generate equity curve and weight allocation plots

### Step 7 — Ablations (`ablations/`)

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

## Hyperparameter Reference (`configs/default.yaml`)

```yaml
# Data
assets: [SPY, QQQ, IEF, GLD, EFA, EEM, VNQ, LQD, SHY, DBC]
train_start: "2010-01-01"
train_end: "2018-12-31"
val_start: "2019-01-01"
val_end: "2020-12-31"
test_start: "2021-01-01"
test_end: "2024-12-31"

# Features
rolling_windows: [1, 5, 20]
vol_window: 20
kf_em_iterations: 10

# Reward
lambda_risk: 0.1       # vol penalty
kappa_turnover: 0.002  # turnover penalty

# SAC
learning_rate: 3.0e-4
buffer_size: 100000
batch_size: 256
tau: 0.005
gamma: 0.99
train_freq: 1
gradient_steps: 1
total_timesteps: 1000000

# PPO (fallback)
ppo_n_steps: 2048
ppo_batch_size: 64
ppo_n_epochs: 10
ppo_learning_rate: 3.0e-4

# Transaction costs (backtest)
cost_per_trade_bps: 10
```

---

## Resources & APIs

| Resource | Purpose | Notes |
|---|---|---|
| `yfinance` | OHLCV data, VIX | Free, no key required |
| FRED API | Yield curve (10Y–2Y) | Free key at fred.stlouisfed.org; alternatively compute from yfinance treasury tickers |
| Alpaca Markets API | Live/paper trading data (optional) | Free paper trading account |
| `gymnasium` | RL environment interface | `pip install gymnasium` |
| `stable-baselines3` | SAC and PPO implementations | `pip install stable-baselines3[extra]` |
| `pykalman` | Kalman filter with EM fitting | `pip install pykalman` |
| `PyTorch` | Neural network backend for SB3 | `pip install torch` |
| `pandas`, `numpy` | Data manipulation | Standard |
| `scipy` | Mean-variance optimization baseline | `scipy.optimize.minimize` |
| `matplotlib`, `seaborn` | Plotting | Training curves, equity curves |
| `PyYAML` | Config management | `pip install pyyaml` |

---

## requirements.txt

```
gymnasium>=0.29.0
stable-baselines3[extra]>=2.2.0
pykalman>=0.9.7
torch>=2.1.0
yfinance>=0.2.36
pandas>=2.0.0
numpy>=1.26.0
scipy>=1.11.0
matplotlib>=3.8.0
seaborn>=0.13.0
pyyaml>=6.0
fredapi>=0.5.0
jupyter>=1.0.0
pytest>=7.4.0
```

---

## Success Criteria

| Metric | Target |
|---|---|
| Net-of-cost Sharpe vs. equal-weight | +15–30% on test period |
| Net-of-cost Sharpe vs. mean-variance | Positive improvement |
| Annual turnover | < 5x portfolio value |
| Max drawdown | < buy-and-hold drawdown |
| KF ablation lift | KF state Sharpe > EWMA state Sharpe on val set |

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
