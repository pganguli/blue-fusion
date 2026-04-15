"""
track_env.py
------------
Generic highway-env environment built from any track in the maps/ directory.

Each maps/<Name>/ directory must contain:
    <Name>_centerline.tsv   — tab-separated x_m, y_m columns (metres, closed loop)
    <Name>_map.yaml         — metadata: track_width, resolution, origin, start_pose

Usage
-----
    import track_env          # registers "track-v0" with gym
    env = gym.make("track-v0", config={"track_name": "Spa", ...})

Configuration keys (override via the config dict passed to gym.make)
--------------------------------------------------------------------
    track_name       str    Track folder name, e.g. "Spa", "Monza"   (default: "Austin")
    scale            float  Multiply all coordinates by this factor   (default: 1.0)
    lane_width       float  Override the track_width in the YAML      (default: None → YAML)
    subsample        int    Keep every Nth centireline point          (default: 5)
    other_vehicles   int    Number of NPC vehicles                    (default: 0)
    terminate_off_road bool  End episode when off-road                (default: False)
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import gymnasium as gym

from highway_env.envs.racetrack_env import RacetrackEnv
from highway_env.road.lane import LineType, PolyLaneFixedWidth
from highway_env.road.road import Road, RoadNetwork


class _CoarsePolyLane(PolyLaneFixedWidth):
    """PolyLaneFixedWidth with a 4 m spline-sample pitch instead of 1 m.

    The base class delegates to LinearSpline2D, which pre-samples at
    PARAM_CURVE_SAMPLE_DISTANCE m intervals for its internal pose lookup
    table.  That table drives both Frenet conversion and pygame rendering:
    at 1 m/sample a 1973 m track builds ~1973 poses drawn every frame.
    Raising the pitch to 4 m cuts that ~4× with negligible geometric error
    on a track whose tightest corner is ≥15 m radius.

    PARAM_CURVE_SAMPLE_DISTANCE is defined on LinearSpline2D (not on
    PolyLaneFixedWidth), so we patch it on the spline class for the
    duration of __init__ then restore the original value.
    """

    _SAMPLE_DISTANCE = 4  # metres between spline samples

    def __init__(self, *args, **kwargs) -> None:
        from highway_env.road.spline import LinearSpline2D

        orig = LinearSpline2D.PARAM_CURVE_SAMPLE_DISTANCE
        LinearSpline2D.PARAM_CURVE_SAMPLE_DISTANCE = self._SAMPLE_DISTANCE
        try:
            super().__init__(*args, **kwargs)
        finally:
            LinearSpline2D.PARAM_CURVE_SAMPLE_DISTANCE = orig


MAPS_DIR = Path(__file__).parent / "maps"


def _parse_yaml(path: Path) -> dict:
    """Minimal parser for the flat key: value YAML files in maps/."""
    result = {}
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


class TrackEnv(RacetrackEnv):
    """A highway-env racetrack loaded from a maps/ centerline TSV.

    The centerline is split into four equal quarter-segments (a→b→c→d→a) so
    the road network forms a closed loop and the vehicle can lap indefinitely.
    Both lane indices 0 and 1 are registered on each segment so that the
    parent class vehicle-spawning logic works unchanged.
    """

    @classmethod
    def default_config(cls) -> dict:
        cfg = super().default_config()
        cfg.update(
            {
                # Replace the OccupancyGrid observation (default for RacetrackEnv)
                # with a lightweight Kinematics table.  The OccupancyGrid calls
                # lane.position() ~540 times per step (once per grid cell × lane
                # segment) via fill_road_layer_by_lanes, consuming >90% of step
                # time on a PolyLaneFixedWidth track.  Our autopilot never reads
                # the observation — it uses env.unwrapped.vehicle directly — so
                # the cheapest valid observation type is used here.
                "observation": {
                    "type": "Kinematics",
                    "vehicles_count": 1,
                    "features": ["x", "y", "vx", "vy"],
                    "normalize": False,
                },
                "track_name": "Austin",
                "scale": 1.0,
                "lane_width": 5,
                "subsample": 5,
                "other_vehicles": 0,
                "terminate_off_road": False,
            }
        )
        return cfg

    def _make_road(self) -> None:
        name = self.config["track_name"]
        track_dir = MAPS_DIR / name
        cache_path = track_dir / f"{name}_prescaled.npz"

        # ── load from pre-computed cache if available ────────────────────────
        if cache_path.exists() and self.config["scale"] == 1.0:
            data = np.load(cache_path)
            cached_lane_w = float(data["lane_w"])
            cfg_lane_w = self.config["lane_width"] or cached_lane_w
            if cfg_lane_w == cached_lane_w:
                self.centerline_pts = data["centerline_pts"]
                pts_net = data["pts_net"]
                lane_w = cached_lane_w
                # build road network from pre-computed coarse points, then return
                self._build_network(pts_net, lane_w)
                return

        # ── fallback: compute from scratch ───────────────────────────────────
        df = pd.read_csv(track_dir / f"{name}_centerline.tsv", sep="\t")
        pts_raw = df[["x_m", "y_m"]].to_numpy()

        meta = _parse_yaml(track_dir / f"{name}_map.yaml")
        lane_w = self.config["lane_width"] or meta["track_width"]

        t = np.diff(pts_raw, axis=0)
        t_len = np.linalg.norm(t, axis=1)
        unit_t = t / (t_len[:, None] + 1e-9)
        sin_da = unit_t[:-1, 0] * unit_t[1:, 1] - unit_t[:-1, 1] * unit_t[1:, 0]
        avg_ds = (t_len[:-1] + t_len[1:]) / 2
        kappa = np.abs(sin_da) / (avg_ds + 1e-9)
        r_min = 1.0 / np.percentile(kappa, 99)

        auto_scale = max(self.config["scale"], lane_w * 3.0 / r_min)
        pts_full = pts_raw * auto_scale

        self.centerline_pts = np.vstack([pts_full, pts_full[:1]])
        step = max(1, self.config["subsample"])
        pts_net = np.vstack([pts_full[::step], pts_full[:1]])

        self._build_network(pts_net, lane_w)

    def _build_network(self, pts_net: np.ndarray, lane_w: float) -> None:
        """Build the RoadNetwork from a (possibly coarse) array of centerline points."""
        n = len(pts_net)
        breaks = [0, n // 4, n // 2, 3 * n // 4, n]
        node_pairs = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")]

        net = RoadNetwork()
        first_lane = None
        for (src, dst), (i0, i1) in zip(node_pairs, zip(breaks, breaks[1:])):
            seg = [tuple(p) for p in pts_net[i0 : i1 + 1]]
            for _ in range(2):
                lane = _CoarsePolyLane(
                    seg,
                    width=lane_w,
                    line_types=(LineType.CONTINUOUS, LineType.CONTINUOUS),
                )
                if first_lane is None:
                    first_lane = lane
                net.add_lane(src, dst, lane)

        self.lane = first_lane
        self.road = Road(
            network=net,
            np_random=self.np_random,
            record_history=self.config["show_trajectories"],
        )

    def _make_vehicles(self) -> None:
        """Spawn the ego vehicle at a fixed, known-good position near the track start."""
        lane_index = ("a", "b", 0)
        self.road.network.get_lane(lane_index)
        # Place 5 m along the first segment so there is no ambiguity about direction.
        ego = self.action_type.vehicle_class.make_on_lane(  # type: ignore
            self.road, lane_index, longitudinal=5.0, speed=5.0
        )
        self.road.vehicles.append(ego)
        self.controlled_vehicles = [ego]
        self.vehicle = ego


gym.register(id="track-v0", entry_point=TrackEnv)  # type: ignore
