"""
tune.py
-------
Data collection and noise covariance calibration using highway-env.

Provides:
    collect_data        — drive in highway-v0 and log ground-truth + noisy sensor readings
    calibrate_matrices  — estimate Q, P1, P2, P12 from a collected DataFrame
"""

import gymnasium as gym
import highway_env  # noqa: F401  (registers highway-env environments)
import numpy as np
import pandas as pd

from lti_model import bicycle_model_step
from dtypes import Control, Covariance, State


def collect_data(num_steps: int = 500) -> pd.DataFrame:
    """Drive manually in the highway-v0 environment and log sensor readings.

    Two simulated noisy sensors are recorded at each step:
        - Sensor 1: GPS-like  (high position noise, low velocity noise)
        - Sensor 2: Odom-like (low position noise, high heading noise)

    Args:
        num_steps: Maximum number of simulation steps to collect.

    Returns:
        DataFrame with columns: x, y, v, psi (ground truth),
        a, delta (controls), x1/y1/v1/psi1 (sensor 1), x2/y2/v2/psi2 (sensor 2).
    """
    print("ACTION: Use ARROW KEYS to drive. Collect data for calibration.")
    config = {"manual_control": True, "action": {"type": "ContinuousAction"}}
    env = gym.make("highway-v0", render_mode="human", config=config)
    env.reset()

    data_log = []
    for _ in range(num_steps):
        action = np.array([0.0, 0.0])  # overridden by keyboard in manual_control mode
        _, _, done, truncated, _ = env.step(action)

        ego = env.unwrapped.vehicle  # type: ignore
        px, py = ego.position

        data_log.append(
            {
                "x": px,
                "y": py,
                "v": ego.speed,
                "psi": ego.heading,
                "a": ego.action["acceleration"],
                "delta": ego.action["steering"],
                # Sensor 1: GPS-like
                "x1": px + np.random.normal(0, 0.5),
                "y1": py + np.random.normal(0, 0.5),
                "v1": ego.speed + np.random.normal(0, 0.1),
                "psi1": ego.heading + np.random.normal(0, 0.02),
                # Sensor 2: Odometry-like
                "x2": px + np.random.normal(0, 0.1),
                "y2": py + np.random.normal(0, 0.1),
                "v2": ego.speed + np.random.normal(0, 0.3),
                "psi2": ego.heading + np.random.normal(0, 0.1),
            }
        )
        if done or truncated:
            break

    env.close()
    return pd.DataFrame(data_log)


def calibrate_matrices(
    df: pd.DataFrame, wheelbase: float, dt: float
) -> tuple[Covariance, Covariance, Covariance, Covariance]:
    """Estimate noise covariance matrices from a collected driving DataFrame.

    Args:
        df:        DataFrame produced by :func:`collect_data`.
        wheelbase: Vehicle wheelbase used by the bicycle model (metres).
        dt:        Simulation time step (seconds).

    Returns:
        (P1, P2, P12, Q) — sensor 1 covariance, sensor 2 covariance,
        initial cross-covariance, and process noise covariance.
    """
    truth_cols = ["x", "y", "v", "psi"]

    err1 = np.asarray(df[["x1", "y1", "v1", "psi1"]]) - np.asarray(df[truth_cols])
    err2 = np.asarray(df[["x2", "y2", "v2", "psi2"]]) - np.asarray(df[truth_cols])

    P1 = Covariance(np.cov(err1, rowvar=False))
    P2 = Covariance(np.cov(err2, rowvar=False))
    P12_init = Covariance(np.cov(err1, err2, rowvar=False)[:4, 4:])

    # Process noise Q: model-vs-reality mismatch
    x_t = np.asarray(df[truth_cols].iloc[:-1])
    x_next = np.asarray(df[truth_cols].iloc[1:])
    u_a = np.asarray(df["a"].iloc[:-1])
    u_delta = np.asarray(df["delta"].iloc[:-1])

    q_errors = []
    for i in range(len(x_t)):
        state = State.from_vec(x_t[i])
        ctrl = Control(a=u_a[i], delta=u_delta[i])
        pred = bicycle_model_step(state, ctrl, wheelbase, dt).to_vec().flatten()
        q_errors.append(x_next[i] - pred)

    Q = Covariance(
        np.cov(np.array(q_errors), rowvar=False)
        + np.eye(4) * 1e-9  # numerical stability
    )

    return P1, P2, P12_init, Q
