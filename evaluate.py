"""
evaluate.py
-----------
Closed-loop evaluation: drive racetrack-v0 using estimated state from
sensor 1 only, propagated sensor 2 only, or the BLUE-fused estimate.

The autopilot steers and accelerates based solely on the chosen estimate,
so estimation errors directly degrade driving performance.  Ground-truth
lateral lane error and speed-tracking error are recorded as metrics.
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import highway_env  # noqa: F401
import numpy as np

from blue import fuse_estimates
from dtypes import Control, Covariance, State
from lti_model import bicycle_model_step, get_jacobian

# ── Sensor noise (must match tune.py) ────────────────────────────────────────
_S1_STD = dict(x=0.5, y=0.5, v=0.5, psi=0.1)   # edge: noisy
_S2_STD = dict(x=0.1, y=0.1, v=0.1, psi=0.02)  # cloud: accurate, delayed

# ── Sim config (must match tune.py) ──────────────────────────────────────────
_ENV_CONFIG = {
    "observation": {
        "type": "Kinematics",
        "vehicles_count": 1,
        "features": ["x", "y", "vx", "vy"],
        "normalize": False,
    },
    "action": {"type": "ContinuousAction", "longitudinal": True, "lateral": True},
    "other_vehicles": 0,
    "simulation_frequency": 10,
    "policy_frequency": 10,
}


def run_closed_loop(
    P1: Covariance,
    P2: Covariance,
    P12: Covariance,
    Q: Covariance,
    wheelbase: float,
    dt: float,
    dn: int,
    mode: str = "fused",
    num_steps: int = 500,
    speed_mean: float = 8.0,
    speed_amp: float = 3.0,
    speed_period: float = 20.0,
) -> dict:
    """Run one closed-loop episode and return driving performance metrics.

    Args:
        P1, P2, P12, Q:  Calibrated covariance matrices from tune.calibrate_matrices.
        wheelbase:        Vehicle wheelbase (m).
        dt:               Policy timestep in seconds (1 / policy_frequency).
        dn:               Sensor-2 delay in timesteps.
        mode:             Which estimate the autopilot uses: "s1", "s2", or "fused".
        num_steps:        Maximum episode length in steps.
        speed_mean, speed_amp, speed_period:
                          Sine-wave speed setpoint parameters (must match tune.py).

    Returns:
        dict with keys:
            lat_errors      list[float]  — |lateral offset from lane centre| (m) each step
            speed_errors    list[float]  — |speed - target| (m/s) each step
            steps_completed int          — actual steps run (may be < num_steps)
    """
    config = {**_ENV_CONFIG, "duration": num_steps}
    env = gym.make("racetrack-v0", render_mode="rgb_array", config=config)
    env.reset()

    # Ring buffers: s2_buf holds dn+1 sensor-2 readings so that s2_buf[0] is
    # always the reading from exactly dn steps ago; u_buf holds the dn controls
    # applied during those same steps for bicycle-model propagation.
    s2_buf: deque[State] = deque(maxlen=dn + 1)
    u_buf:  deque[Control] = deque(maxlen=dn)

    lat_errors:   list[float] = []
    speed_errors: list[float] = []

    # Current fused/propagated estimate — seeded from ground truth before the
    # first action so the car starts moving in the right direction.
    ego0 = env.unwrapped.vehicle
    est = State(x=ego0.position[0], y=ego0.position[1],
                v=ego0.speed, psi=ego0.heading)
    x2_prop = est

    for step in range(num_steps):
        t = step * dt
        target_speed = speed_mean + speed_amp * np.sin(2 * np.pi * t / speed_period)

        ego = env.unwrapped.vehicle

        # ── Read sensors from current ground-truth state ──────────────────
        px, py, v_gt, psi_gt = ego.position[0], ego.position[1], ego.speed, ego.heading

        s1 = State(
            x=px  + np.random.normal(0, _S1_STD["x"]),
            y=py  + np.random.normal(0, _S1_STD["y"]),
            v=v_gt + np.random.normal(0, _S1_STD["v"]),
            psi=psi_gt + np.random.normal(0, _S1_STD["psi"]),
        )
        s2_now = State(
            x=px  + np.random.normal(0, _S2_STD["x"]),
            y=py  + np.random.normal(0, _S2_STD["y"]),
            v=v_gt + np.random.normal(0, _S2_STD["v"]),
            psi=psi_gt + np.random.normal(0, _S2_STD["psi"]),
        )
        s2_buf.append(s2_now)

        # ── Propagate delayed sensor-2 forward and fuse ───────────────────
        if len(s2_buf) == dn + 1 and len(u_buf) == dn:
            x2_prop = s2_buf[0]   # reading from dn steps ago
            P2_prop  = P2
            P12_prop = P12
            for u in u_buf:       # controls applied during those dn steps
                F = get_jacobian(x2_prop, u, wheelbase, dt)
                x2_prop  = bicycle_model_step(x2_prop, u, wheelbase, dt)
                P2_prop  = Covariance(F @ P2_prop.mat  @ F.T + Q.mat)
                P12_prop = Covariance(P12_prop.mat @ F.T)
            fused, _ = fuse_estimates(s1, P1, x2_prop, P2_prop, P12_prop)
        else:
            # Warm-up: dn-step history not yet full — drive on sensor 1 only
            fused = s1

        # ── Select the estimate that drives the car ───────────────────────
        if mode == "gt":
            est = State(x=px, y=py, v=v_gt, psi=psi_gt)
        elif mode == "s1":
            est = s1
        elif mode == "s2":
            est = x2_prop
        else:
            est = fused

        # ── Autopilot using estimated state ───────────────────────────────
        long, lat_est = ego.lane.local_coordinates(np.array([est.x, est.y]))
        psi_lane  = ego.lane.heading_at(long)
        psi_error = (psi_lane - est.psi + np.pi) % (2 * np.pi) - np.pi

        steering = float(np.clip(2.0 * psi_error - 0.3 * lat_est, -1.0, 1.0))
        accel    = float(np.clip(target_speed - est.v, -1.0, 1.0))

        _, _, done, truncated, _ = env.step(np.array([accel, steering]))

        # ── Record applied control for next propagation ───────────────────
        ego_post = env.unwrapped.vehicle
        u_buf.append(Control(
            a=ego_post.action["acceleration"],
            delta=ego_post.action["steering"],
        ))

        # ── Ground-truth driving metrics ──────────────────────────────────
        _, lat_gt = ego_post.lane.local_coordinates(ego_post.position)
        lat_errors.append(abs(lat_gt))
        speed_errors.append(abs(ego_post.speed - target_speed))

        if done or truncated:
            break

    env.close()
    return {
        "lat_errors":      lat_errors,
        "speed_errors":    speed_errors,
        "steps_completed": len(lat_errors),
    }
