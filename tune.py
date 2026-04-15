"""
tune.py
-------
Data collection and noise covariance calibration using highway-env.

Provides:
    collect_data        — drive in highway-v0 and log ground-truth + noisy sensor readings
    calibrate_matrices  — estimate Q, P1, P2, P12 from a collected DataFrame
"""

import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import highway_env  # noqa: F401  (registers highway-env environments)
import track_env  # noqa: F401  (registers track-v0)
import numpy as np
import pandas as pd

from lti_model import bicycle_model_step
from dtypes import Control, Covariance, State


def collect_data(
    num_steps: int = 500,
    dt: float = 0.1,
    video_folder: str | None = None,
) -> pd.DataFrame:
    """Drive autonomously in the default racetrack-v0 and log sensor readings.

    A proportional lane-following controller maintains ~8 m/s and tracks the
    lane centre, producing rich heading and position variation for calibration.

    Two simulated noisy sensors are recorded at each step:
        - Sensor 1: GPS-like  (high position noise, low velocity noise)
        - Sensor 2: Odom-like (low position noise, high heading noise)

    Args:
        num_steps:    Maximum number of simulation steps to collect.
        video_folder: If given, record a video to this directory.  Each
                      intermediate simulation frame is captured so the video
                      plays back at the correct speed regardless of policy
                      frequency.  Pass None (default) to skip recording.

    Returns:
        DataFrame with columns: x, y, v, psi (ground truth),
        a, delta (controls), x1/y1/v1/psi1 (sensor 1), x2/y2/v2/psi2 (sensor 2).
    """
    config = {
        # Kinematics is ~10× faster than the default OccupancyGrid: it skips
        # fill_road_layer_by_lanes which calls lane.position() hundreds of times
        # per step.  normalize=False avoids pandas arithmetic overhead.
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 1,
            "features": ["x", "y", "vx", "vy"],
            "normalize": False,
        },
        "action": {"type": "ContinuousAction", "longitudinal": True, "lateral": True},
        # No NPC vehicles — halves get_closest_lane_index / kinematics.step calls.
        "other_vehicles": 0,
        # Reduce simulation substeps from the default 15 to 3.  The autopilot
        # runs at policy frequency, not substep frequency, so fidelity is
        # unchanged.  Each substep calls get_closest_lane_index per vehicle,
        # which is the next largest cost after observation.
        "simulation_frequency": 10,
        "policy_frequency": 10,
        "duration": num_steps,
    }
    env = gym.make("racetrack-v0", render_mode="rgb_array", config=config)

    if video_folder is not None:
        env = RecordVideo(
            env,
            video_folder=video_folder,
            episode_trigger=lambda _: True,
        )
        # Give highway-env a handle to the wrapper so it can push intermediate
        # simulation frames (not just policy-step frames) into the video.
        env.unwrapped.set_record_video_wrapper(env)  # type: ignore

    env.reset()

    # Speed setpoint: 8 m/s mean ± 3 m/s sine wave with a 20 s period.
    speed_mean = 8.0   # m/s
    speed_amp  = 3.0   # m/s
    speed_period = 20.0  # seconds

    data_log = []
    for step in range(num_steps):
        t = step * dt  # simulation time in seconds
        target_speed = speed_mean + speed_amp * np.sin(2 * np.pi * t / speed_period)

        ego = env.unwrapped.vehicle  # type: ignore

        # Lane-following autopilot: CircularLane/StraightLane provide reliable
        # local_coordinates and heading_at, so use them directly.
        long, lat = ego.lane.local_coordinates(ego.position)
        psi_lane = ego.lane.heading_at(long)

        psi_error = psi_lane - ego.heading
        psi_error = (psi_error + np.pi) % (2 * np.pi) - np.pi

        steering = float(np.clip(2.0 * psi_error - 0.3 * lat, -1.0, 1.0))
        accel = float(np.clip(target_speed - ego.speed, -1.0, 1.0))
        action = np.array([accel, steering])

        _, _, done, truncated, _ = env.step(action)
        env.render()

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
                # Sensor 1: edge DNN — low latency, high noise
                "x1": px + np.random.normal(0, 0.5),
                "y1": py + np.random.normal(0, 0.5),
                "v1": ego.speed + np.random.normal(0, 0.5),
                "psi1": ego.heading + np.random.normal(0, 0.1),
                # Sensor 2: cloud DNN — high accuracy, but delayed
                "x2": px + np.random.normal(0, 0.1),
                "y2": py + np.random.normal(0, 0.1),
                "v2": ego.speed + np.random.normal(0, 0.1),
                "psi2": ego.heading + np.random.normal(0, 0.02),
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
