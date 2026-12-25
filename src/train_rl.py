"""Train real PyTorch/Stable-Baselines3 RL agents (DQN, PPO) in simulation and compare against Webster Fixed-Time."""

from __future__ import annotations

import argparse
import numpy as np
from stable_baselines3 import DQN, PPO

from src.rl_env import FourPhaseTrafficEnv, evaluate_webster_baseline


def compute_webster_splits(rates_vph: np.ndarray, sat_vph: float = 3060.0) -> list[int]:
    y = np.clip(rates_vph / sat_vph, 0.05, 0.45)
    y_sum = float(np.sum(y))
    if y_sum >= 0.9:
        y = y * (0.85 / y_sum)
        y_sum = 0.85
    lost_time = 12.0  # 4 phases * 3s yellow
    cycle = (1.5 * lost_time + 5.0) / max(0.1, 1.0 - y_sum)
    g_eff = max(24.0, cycle - lost_time)
    return [max(6, int(round((yi / y_sum) * g_eff))) for yi in y]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RL agents in 4-phase simulation and benchmark vs Webster")
    parser.add_argument("--timesteps", type=int, default=15000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rates = np.array([750.0, 420.0, 1250.0, 500.0], dtype=np.float32)
    train_env = FourPhaseTrafficEnv(arrival_rates_vph=rates)

    # Generate fixed evaluation arrival trace so Webster and RL face identical traffic
    rng = np.random.default_rng(args.seed)
    eval_steps = train_env.episode_seconds
    t_idx = np.arange(eval_steps)[:, None]
    waves = 1.0 + 0.35 * np.sin(2.0 * np.pi * t_idx / 90.0 + np.array([0.0, 1.5, 3.0, 4.5]))
    lambdas = (rates / 3600.0) * waves
    eval_trace = rng.poisson(lambdas).astype(np.float32)

    webster_splits = compute_webster_splits(rates)
    eval_env = FourPhaseTrafficEnv(arrival_rates_vph=rates)
    webster_res = evaluate_webster_baseline(eval_env, webster_splits, eval_trace)

    models = {
        "DQN": DQN("MlpPolicy", train_env, learning_rate=1e-3, verbose=0, seed=args.seed),
        "PPO": PPO("MlpPolicy", train_env, learning_rate=3e-4, verbose=0, seed=args.seed),
    }

    results = [webster_res]
    for name, model in models.items():
        model.learn(total_timesteps=args.timesteps)
        eval_env.set_arrival_trace(eval_trace)
        obs, _ = eval_env.reset()
        tot_r = 0.0
        info = {}
        while True:
            act, _ = model.predict(obs, deterministic=True)
            obs, r, done, _, info = eval_env.step(int(act))
            tot_r += r
            if done:
                break
        results.append(
            {
                "policy": name,
                "reward": round(tot_r, 2),
                "total_wait": round(info.get("total_wait", 0.0), 1),
                "throughput": int(info.get("throughput", 0)),
                "switches": int(info.get("switches", 0)),
            }
        )

    print("Fair 4-Phase (N-S-E-W) Evaluation on Identical Traffic Arrival Trace:")
    for row in results:
        print(row)


if __name__ == "__main__":
    main()
