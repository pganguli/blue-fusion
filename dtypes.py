"""
dtypes.py
---------
Core data types for the cloud scheduling / sensor fusion pipeline.

Defines:
    Matrix4x4  — type alias for a 4x4 NumPy array
    State      — 4-DOF vehicle state (x, y, v, psi)
    Control    — vehicle control inputs (acceleration, steering angle)
    Covariance — validated 4x4 covariance matrix wrapper
"""

import numpy as np
from typing import NamedTuple

type Matrix4x4 = np.ndarray


class State(NamedTuple):
    """4-DOF vehicle state: position (x, y), speed (v), and heading (psi)."""

    x: float
    y: float
    v: float
    psi: float

    def to_vec(self) -> np.ndarray:
        """Return state as a (4, 1) column vector."""
        return np.array([[self.x], [self.y], [self.v], [self.psi]])

    @classmethod
    def from_vec(cls, vec: np.ndarray) -> "State":
        """Construct a State from a flat or column vector of length 4."""
        v = vec.flatten()
        return cls(x=float(v[0]), y=float(v[1]), v=float(v[2]), psi=float(v[3]))


class Control(NamedTuple):
    """Vehicle control inputs."""

    a: float  # acceleration (m/s²)
    delta: float  # steering angle (rad)


class Covariance:
    """Wrapper around a 4x4 NumPy covariance matrix with shape validation."""

    def __init__(self, data: np.ndarray) -> None:
        if data.shape != (4, 4):
            raise ValueError(f"Expected 4x4, got {data.shape}")
        self.mat: Matrix4x4 = data
