"""
prescale.py
-----------
One-time script: pre-compute the auto-scaled centerline for every track in
maps/ and write a compact .npz cache file beside each TSV.

Run once from the project root:
    python prescale.py

Each maps/<Name>/<Name>_prescaled.npz contains:
    centerline_pts  (n+1, 2)  full-resolution scaled centerline (for autopilot)
    pts_net         (m+1, 2)  coarsely subsampled version (for road-network rendering)
    auto_scale      float64   scale factor applied to raw coordinates
    lane_w          float64   lane width the cache was built for

Re-run whenever you change LANE_W, MARGIN, or RENDER_SUBSAMPLE.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

MAPS_DIR = Path(__file__).parent / "maps"

LANE_W = 5.0           # metres — lane width in the simulation
MARGIN = 3.0           # tightest corner radius ≥ LANE_W * MARGIN
RENDER_SUBSAMPLE = 20  # use every Nth point for road-network rendering


def _parse_yaml(path: Path) -> dict:
    result: dict = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, _, raw = line.partition(":")
            raw = raw.strip()
            try:
                result[key.strip()] = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                result[key.strip()] = raw
    return result


def prescale_track(name: str) -> None:
    track_dir = MAPS_DIR / name
    out_path = track_dir / f"{name}_prescaled.npz"

    df = pd.read_csv(track_dir / f"{name}_centerline.tsv", sep="\t")
    pts_raw = df[["x_m", "y_m"]].to_numpy()

    # ── minimum radius of curvature (99th-percentile to ignore noise) ────────
    t = np.diff(pts_raw, axis=0)
    t_len = np.linalg.norm(t, axis=1)
    unit_t = t / (t_len[:, None] + 1e-9)
    sin_da = unit_t[:-1, 0] * unit_t[1:, 1] - unit_t[:-1, 1] * unit_t[1:, 0]
    avg_ds = (t_len[:-1] + t_len[1:]) / 2
    kappa = np.abs(sin_da) / (avg_ds + 1e-9)
    r_min = 1.0 / np.percentile(kappa, 99)

    auto_scale = max(1.0, LANE_W * MARGIN / r_min)
    pts_full = pts_raw * auto_scale
    lap = float(np.linalg.norm(np.diff(pts_full, axis=0), axis=1).sum())

    centerline_pts = np.vstack([pts_full, pts_full[:1]])           # full-res, closed
    pts_net = np.vstack([pts_full[::RENDER_SUBSAMPLE], pts_full[:1]])  # coarse, closed

    np.savez_compressed(
        out_path,
        centerline_pts=centerline_pts,
        pts_net=pts_net,
        auto_scale=np.float64(auto_scale),
        lane_w=np.float64(LANE_W),
    )

    net_pts = len(pts_net)
    print(
        f"  {name:<20s}  r_min={r_min:.2f} m  scale={auto_scale:.1f}×"
        f"  lap={lap:.0f} m  net_pts={net_pts}  → {out_path.name}"
    )


if __name__ == "__main__":
    tracks = sorted(p.name for p in MAPS_DIR.iterdir() if p.is_dir())
    print(
        f"Pre-scaling {len(tracks)} tracks  "
        f"(LANE_W={LANE_W} m, MARGIN={MARGIN}, RENDER_SUBSAMPLE={RENDER_SUBSAMPLE})\n"
    )
    for name in tracks:
        prescale_track(name)
    print("\nDone. Re-run prescale.py if you change LANE_W, MARGIN, or RENDER_SUBSAMPLE.")
