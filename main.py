"""
main.py
-------
Entry point for the cloud scheduling / sensor fusion pipeline.

Workflow:
    1. Collect a calibration trajectory with a ground-truth autopilot.
    2. Calibrate noise covariance matrices from that trajectory.
    3. Run three closed-loop episodes where the autopilot steers using only
       sensor 1 (edge), only sensor 2 (cloud, delayed), or the BLUE-fused
       estimate, and compare driving performance.
"""

import numpy as np
import matplotlib.pyplot as plt

from tune import calibrate_matrices, collect_data
from evaluate import run_closed_loop

LENGTH = 5  # metres
L_WHEELBASE = LENGTH / 2
DT = 0.1   # seconds  (1 / policy_frequency = 1 / 10)
DN = 10    # sensor-2 delay in timesteps  (DN × DT = 1.0 s)

SPEED_MEAN   = 8.0   # m/s — sine-wave setpoint parameters (must match evaluate.py)
SPEED_AMP    = 3.0
SPEED_PERIOD = 20.0

MODES = {
    "gt":    "Ground truth",
    "s1":    "Sensor 1 (edge, noisy)",
    "s2":    "Sensor 2 (cloud, delayed)",
    "fused": "Fused",
}

if __name__ == "__main__":
    # ── Step 1: Calibration run (ground-truth autopilot) ─────────────────────
    print("Collecting calibration data...")
    df_cal = collect_data(num_steps=1000, dt=DT)
    P1, P2, P12, Q = calibrate_matrices(df_cal, L_WHEELBASE, DT)

    print("\n--- Calibration Results ---")
    print(f"Q  (process noise) trace : {np.trace(Q.mat):.6f}")
    print(f"P1 (sensor 1)      trace : {np.trace(P1.mat):.6f}")
    print(f"P2 (sensor 2)      trace : {np.trace(P2.mat):.6f}")

    # ── Step 2: Closed-loop evaluation ───────────────────────────────────────
    results = {}
    for mode, label in MODES.items():
        print(f"\nRunning closed-loop episode: {label} ...")
        results[mode] = run_closed_loop(
            P1, P2, P12, Q,
            wheelbase=L_WHEELBASE,
            dt=DT,
            dn=DN,
            mode=mode,
            num_steps=500,
            speed_mean=SPEED_MEAN,
            speed_amp=SPEED_AMP,
            speed_period=SPEED_PERIOD,
        )
        print(f"  completed {results[mode]['steps_completed']} steps")

    # ── Step 3: Plot ──────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    STYLE = {
        "gt":    dict(color="gray",  linestyle="dotted", linewidth=1.5),
        "s1":    dict(color="green", linestyle="solid",  linewidth=1.0, alpha=0.8),
        "s2":    dict(color="blue",  linestyle="solid",  linewidth=1.0, alpha=0.8),
        "fused": dict(color="red",   linestyle="solid",  linewidth=1.5),
    }

    for mode, label in MODES.items():
        r = results[mode]
        t = np.arange(r["steps_completed"]) * DT
        axes[0].plot(t, r["lat_errors"],   label=label, **STYLE[mode])
        axes[1].plot(t, r["speed_errors"], label=label, **STYLE[mode])

    axes[0].set_ylabel("Lateral error (m)")
    axes[0].set_title("Closed-loop driving performance by estimation mode")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_ylabel("Speed error (m/s)")
    axes[1].set_xlabel("Time (s)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # ── Step 4: RMSE summary ──────────────────────────────────────────────────
    def rmse(errors: list) -> float:
        return float(np.sqrt(np.mean(np.array(errors) ** 2)))

    print("\n--- Closed-loop Driving RMSE ---")
    print(f"{'Mode':<30}  {'Lateral (m)':>12}  {'Speed (m/s)':>12}")
    print("-" * 58)
    for mode, label in MODES.items():
        r = results[mode]
        print(f"{label:<30}  {rmse(r['lat_errors']):>12.4f}  {rmse(r['speed_errors']):>12.4f}")
