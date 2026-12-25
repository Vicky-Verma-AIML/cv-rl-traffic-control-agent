"""Custom 4-Phase (North-South-East-West) Gymnasium Traffic Control Environment."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np

PHASES = ("North", "South", "East", "West")


class FourPhaseTrafficEnv(gym.Env):
    """Closed-loop 4-phase intersection simulator driven by arrival rates [qN, qS, qE, qW]."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        arrival_rates_vph: Sequence[float] = (650.0, 420.0, 1100.0, 480.0),
        saturation_rate_vps: float = 0.85,
        step_seconds: float = 1.0,
        episode_seconds: int = 240,
        min_green_seconds: int = 6,
        yellow_seconds: int = 3,
        switch_penalty: float = 4.0,
    ) -> None:
        super().__init__()
        self.base_rates_vph = np.array(arrival_rates_vph, dtype=np.float32)
        self.sat_per_step = saturation_rate_vps * step_seconds
        self.step_seconds = step_seconds
        self.episode_seconds = episode_seconds
        self.min_green = min_green_seconds
        self.yellow_seconds = yellow_seconds
        self.switch_penalty = switch_penalty

        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(6,), dtype=np.float32)
        self.action_space = spaces.Discrete(4)  # Choose which leg [N, S, E, W] should be Green

        self.queues = np.zeros(4, dtype=np.float32)
        self.active_phase = 0
        self.green_elapsed = 0
        self.yellow_remaining = 0
        self.pending_phase = 0
        self.t = 0
        self.total_wait = 0.0
        self.throughput = 0
        self.switches = 0
        self._trace: Optional[np.ndarray] = None

    def set_arrival_trace(self, trace: np.ndarray) -> None:
        """Supply a deterministic arrival trace of shape (T, 4) for fair baseline vs RL evaluation."""
        self._trace = trace

    def _obs(self) -> np.ndarray:
        q_norm = np.clip(self.queues / 25.0, 0.0, 1.0)
        el_norm = min(1.0, self.green_elapsed / 30.0)
        ph_norm = self.active_phase / 3.0
        return np.array([q_norm[0], q_norm[1], q_norm[2], q_norm[3], el_norm, ph_norm], dtype=np.float32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self.queues = np.zeros(4, dtype=np.float32)
        self.active_phase = 0
        self.green_elapsed = 0
        self.yellow_remaining = 0
        self.pending_phase = 0
        self.t = 0
        self.total_wait = 0.0
        self.throughput = 0
        self.switches = 0
        return self._obs(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        # Spawn vehicles for step t (using trace if provided, else time-varying Poisson demand)
        if self._trace is not None and self.t < len(self._trace):
            arrivals = self._trace[self.t]
        else:
            wave = 1.0 + 0.35 * np.sin(2.0 * np.pi * self.t / 90.0 + np.array([0.0, 1.5, 3.0, 4.5]))
            lambdas = (self.base_rates_vph / 3600.0) * self.step_seconds * wave
            arrivals = self.np_random.poisson(np.clip(lambdas, 0.0, 3.0)).astype(np.float32)

        self.queues += arrivals
        switched = False

        if self.yellow_remaining > 0:
            self.yellow_remaining -= 1
            if self.yellow_remaining == 0:
                self.active_phase = self.pending_phase
                self.green_elapsed = 0
        else:
            if int(action) != self.active_phase and self.green_elapsed >= self.min_green:
                self.pending_phase = int(action)
                self.yellow_remaining = self.yellow_seconds
                self.switches += 1
                switched = True
            else:
                served = min(float(self.queues[self.active_phase]), self.sat_per_step)
                self.queues[self.active_phase] -= served
                self.throughput += int(round(served))
                self.green_elapsed += 1

        step_wait = float(np.sum(self.queues))
        self.total_wait += step_wait
        reward = -(step_wait + (self.switch_penalty if switched else 0.0))

        self.t += 1
        terminated = self.t >= self.episode_seconds
        info = {
            "total_wait": self.total_wait,
            "throughput": self.throughput,
            "switches": self.switches,
            "mean_queue": float(np.mean(self.queues)),
        }
        return self._obs(), reward, terminated, False, info


def evaluate_webster_baseline(
    env: FourPhaseTrafficEnv,
    green_splits: Sequence[int],
    trace: np.ndarray,
) -> Dict[str, float]:
    """Run fixed-time sequential N->S->E->W Webster signal timings on the exact same arrival trace."""
    env.set_arrival_trace(trace)
    env.reset()
    phase_idx = 0
    in_phase = 0
    total_reward = 0.0
    info: Dict[str, float] = {}

    for _ in range(env.episode_seconds):
        target_g = max(4, int(round(green_splits[phase_idx])))
        action = phase_idx
        if in_phase >= target_g:
            phase_idx = (phase_idx + 1) % 4
            action = phase_idx
            in_phase = 0
        else:
            in_phase += 1
        _, r, done, _, info = env.step(action)
        total_reward += r
        if done:
            break

    return {
        "policy": "Webster Fixed",
        "reward": round(total_reward, 2),
        "total_wait": round(info.get("total_wait", 0.0), 1),
        "throughput": int(info.get("throughput", 0)),
        "switches": int(info.get("switches", 0)),
    }
