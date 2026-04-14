"""
lti_model.py
------------
Kinematic bicycle model for vehicle motion prediction.

Provides:
    bicycle_model_step — propagate a State forward by one time step
    get_jacobian        — linearised Jacobian of the model (for EKF / BLUE)
"""

import numpy as np

from dtypes import Control, Matrix4x4, State


def bicycle_model_step(state: State, u: Control, wheelbase: float, dt: float) -> State:
    """Propagate *state* forward by *dt* seconds using the kinematic bicycle model.

    Args:
        state:     Current vehicle state.
        u:         Control input applied over the interval.
        wheelbase: Distance between front and rear axles (metres).
        dt:        Integration time step (seconds).

    Returns:
        Predicted next State.
    """
    beta = np.arctan(0.5 * np.tan(u.delta))
    dx = state.v * np.cos(state.psi + beta)
    dy = state.v * np.sin(state.psi + beta)
    dv = u.a
    dpsi = (state.v / wheelbase) * np.sin(beta)

    new_arr = state.to_vec().flatten() + np.array([dx, dy, dv, dpsi]) * dt
    return State.from_vec(new_arr)


def get_jacobian(state: State, u: Control, wheelbase: float, dt: float) -> Matrix4x4:
    """Return the linearised state-transition Jacobian F at (*state*, *u*).

    Used to propagate covariance matrices forward in time.

    Args:
        state:     State at which to evaluate the Jacobian.
        u:         Control input for the time step.
        wheelbase: Distance between front and rear axles (metres).
        dt:        Integration time step (seconds).

    Returns:
        4x4 Jacobian matrix F.
    """
    beta = np.arctan(0.5 * np.tan(u.delta))
    F = np.eye(4)
    F[0, 2] = np.cos(state.psi + beta) * dt
    F[0, 3] = -state.v * np.sin(state.psi + beta) * dt
    F[1, 2] = np.sin(state.psi + beta) * dt
    F[1, 3] = state.v * np.cos(state.psi + beta) * dt
    F[3, 2] = (1.0 / wheelbase) * np.sin(beta) * dt
    return F
