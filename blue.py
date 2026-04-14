"""
blue.py
-------
Best Linear Unbiased Estimator (BLUE) for fusing two correlated estimates.

Provides:
    fuse_estimates — combine two sensor estimates using the BLUE gain form
"""

import numpy as np

from dtypes import Covariance, State


def fuse_estimates(
    x1: State,
    P1: Covariance,
    x2: State,
    P2: Covariance,
    P12: Covariance,
) -> tuple[State, Covariance]:
    """Fuse two correlated state estimates using the BLUE gain form.

    Args:
        x1:  State estimate from sensor 1.
        P1:  Covariance of x1.
        x2:  State estimate from sensor 2.
        P2:  Covariance of x2.
        P12: Cross-covariance between the two estimates.

    Returns:
        A (fused_state, fused_covariance) tuple.
    """
    v1, v2 = x1.to_vec(), x2.to_vec()

    denom = P1.mat + P2.mat - P12.mat - P12.mat.T
    K = (P1.mat - P12.mat) @ np.linalg.inv(denom)

    fused_vec = v1 - K @ (v1 - v2)
    fused_mat = P1.mat - K @ (P1.mat - P12.mat.T)

    return State.from_vec(fused_vec), Covariance(fused_mat)
