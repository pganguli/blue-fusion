"""
main.py
-------
Entry point for the cloud scheduling / sensor fusion pipeline.

Workflow:
    1. Collect driving data via the highway-v0 simulator.
    2. Calibrate noise covariance matrices from the collected data.
    3. Propagate a delayed sensor-2 estimate forward and fuse it with sensor 1.
"""

import numpy as np

from tune import calibrate_matrices, collect_data
from blue import fuse_estimates
from lti_model import bicycle_model_step, get_jacobian
from dtypes import Control, Covariance, State

LENGTH = 5  # metres
L_WHEELBASE = LENGTH / 2
DT = 0.01  # seconds
DN = 10  # sensor-2 delay in time steps

if __name__ == "__main__":
    # Step 1: Drive and collect sensor data
    df_sim = collect_data(num_steps=500)

    # Step 2: Calibrate noise matrices from the collected trajectory
    P1, P2, P12, Q = calibrate_matrices(df_sim, L_WHEELBASE, DT)

    print("\n--- Calibration Results ---")
    print(f"Q (Process Noise) Trace : {np.trace(Q.mat):.6f}")
    print(f"P1 (Sensor 1)     Trace : {np.trace(P1.mat):.6f}")

    # Step 3: Run a single fusion cycle as a smoke test
    # Fresh noisy sensor draws from ground truth (independent of calibration data)
    rng = np.random.default_rng()

    gt_k = df_sim[["x", "y", "v", "psi"]].iloc[-1]
    sample_x1 = State(
        x=gt_k["x"] + rng.normal(0, 0.5),
        y=gt_k["y"] + rng.normal(0, 0.5),
        v=gt_k["v"] + rng.normal(0, 0.1),
        psi=gt_k["psi"] + rng.normal(0, 0.02),
    )

    gt_delayed = df_sim[["x", "y", "v", "psi"]].iloc[-(DN + 1)]
    sample_x2_delayed = State(
        x=gt_delayed["x"] + rng.normal(0, 0.1),
        y=gt_delayed["y"] + rng.normal(0, 0.1),
        v=gt_delayed["v"] + rng.normal(0, 0.3),
        psi=gt_delayed["psi"] + rng.normal(0, 0.1),
    )

    # Controls applied between k-DN and k
    u_history = [
        Control(a=df_sim["a"].iloc[i], delta=df_sim["delta"].iloc[i])
        for i in range(-(DN + 1), -1)
    ]

    # Propagate the delayed sensor-2 estimate forward to time k
    x2_prop = sample_x2_delayed
    P2_prop = P2
    P12_prop = P12

    for u in u_history:
        F = get_jacobian(x2_prop, u, L_WHEELBASE, DT)
        x2_prop = bicycle_model_step(x2_prop, u, L_WHEELBASE, DT)
        P2_prop = Covariance(F @ P2_prop.mat @ F.T + Q.mat)
        P12_prop = Covariance(P12_prop.mat @ F.T)

    # Fuse the two contemporaneous estimates
    fused_state, _ = fuse_estimates(sample_x1, P1, x2_prop, P2_prop, P12_prop)

    print("\n--- Fusion Test ---")
    print(f"Sensor 1 velocity   : {sample_x2_delayed.v:.2f} m/s")
    print(f"Fused velocity      : {fused_state.v:.2f} m/s")
    print(f"Ground truth velocity: {df_sim['v'].iloc[-1]:.2f} m/s")
