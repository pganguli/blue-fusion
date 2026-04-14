"""
custom_racetrack.py
-------------------
A simple oval racetrack registered as "oval-racetrack-v0".

Layout (standard math coords, y increases upward):

    a -------- top straight (east) -------- b
    |                                       |
  west arc (right turn)               east arc (right turn)
    |                                       |
    d ------- bottom straight (west) ------ c

Both ends are right-hand semicircles (clockwise=False in highway-env),
so the vehicle always turns CW when viewed from above.

Verified junction geometry:
    R  = 25 m  (arc radius to lane centreline)
    H  = 2.5 m (half lane width)

    a: x=0,   y=+H  (outer) / -H  (inner)
    b: x=100, y=+H  (outer) / -H  (inner)
    c: x=100, y=-2R-H (outer) / -2R+H (inner)
    d: x=0,   y=-2R-H (outer) / -2R+H (inner)
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym

from highway_env.envs.racetrack_env import RacetrackEnv
from highway_env.road.lane import CircularLane, LineType, StraightLane
from highway_env.road.road import Road, RoadNetwork


class OvalRacetrackEnv(RacetrackEnv):
    """An oval racetrack: two 100 m straights joined by two r=25 m semicircles."""

    def _make_road(self) -> None:
        net = RoadNetwork()
        W = 5.0    # lane width (m)
        R = 25.0   # arc radius to lane centre (m)
        H = W / 2  # half-width = 2.5 m

        # ── a → b : top straight, heading east ──────────────────────────────
        top_outer = StraightLane(
            [0, H], [100, H], width=W,
            line_types=(LineType.CONTINUOUS, LineType.STRIPED),
        )
        net.add_lane("a", "b", top_outer)
        net.add_lane("a", "b", StraightLane(
            [0, -H], [100, -H], width=W,
            line_types=(LineType.STRIPED, LineType.CONTINUOUS),
        ))

        # ── b → c : east semicircle, clockwise=False (right turn) ───────────
        # center = [100, -R]; outer r = R+H, inner r = R-H
        # start_phase = π/2  → pos [100, H],     heading 0 (east)
        # end_phase   = -π/2 → pos [100, -2R-H], heading -π (west)
        east_cx, east_cy = 100.0, -R
        net.add_lane("b", "c", CircularLane(
            [east_cx, east_cy], R + H,
            np.deg2rad(90), np.deg2rad(-90),
            clockwise=False, width=W,
            line_types=(LineType.CONTINUOUS, LineType.STRIPED),
        ))
        net.add_lane("b", "c", CircularLane(
            [east_cx, east_cy], R - H,
            np.deg2rad(90), np.deg2rad(-90),
            clockwise=False, width=W,
            line_types=(LineType.STRIPED, LineType.CONTINUOUS),
        ))

        # ── c → d : bottom straight, heading west ───────────────────────────
        net.add_lane("c", "d", StraightLane(
            [100, -2 * R - H], [0, -2 * R - H], width=W,
            line_types=(LineType.CONTINUOUS, LineType.STRIPED),
        ))
        net.add_lane("c", "d", StraightLane(
            [100, -2 * R + H], [0, -2 * R + H], width=W,
            line_types=(LineType.STRIPED, LineType.CONTINUOUS),
        ))

        # ── d → a : west semicircle, clockwise=False (right turn) ───────────
        # center = [0, -R]; outer r = R+H, inner r = R-H
        # start_phase = -π/2  → pos [0, -2R-H], heading -π (west)
        # end_phase   = -3π/2 → pos [0,    +H], heading  0 (east)
        west_cx, west_cy = 0.0, -R
        net.add_lane("d", "a", CircularLane(
            [west_cx, west_cy], R + H,
            np.deg2rad(-90), np.deg2rad(-270),
            clockwise=False, width=W,
            line_types=(LineType.CONTINUOUS, LineType.STRIPED),
        ))
        net.add_lane("d", "a", CircularLane(
            [west_cx, west_cy], R - H,
            np.deg2rad(-90), np.deg2rad(-270),
            clockwise=False, width=W,
            line_types=(LineType.STRIPED, LineType.CONTINUOUS),
        ))

        self.lane = top_outer
        self.road = Road(
            network=net,
            np_random=self.np_random,
            record_history=self.config["show_trajectories"],
        )


gym.register(id="oval-racetrack-v0", entry_point=OvalRacetrackEnv)
