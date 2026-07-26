# RL-Based Dynamic Portfolio Rebalancing with Kalman Filter State Estimation

## Project Overview

An RL agent (SAC/PPO) trained to make continuous, adaptive portfolio rebalancing decisions — replacing static rules with a learned policy that optimizes long-run risk-adjusted returns net of transaction costs. Kalman filter preprocessing replaces raw EWMA momentum features with cleaner trend estimates and uncertainty signals, giving the agent information that lookback windows cannot express.

**Target:** 15–30% net-of-cost Sharpe improvement vs. equal-weight and mean-variance baselines on held-out test data.

---

The step-by-step implementation plan lives in [buildplan.md](buildplan.md).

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
